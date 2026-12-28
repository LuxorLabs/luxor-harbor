"""Live tests against Luxor production.

Run with ``LUXOR_API_KEY=... uv run pytest -m live``. Each test creates and
terminates real VMs.
"""

import os
import re
import time
from pathlib import Path

import pytest
from harbor.environments.base import SandboxBuildFailedError
from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.paths import TrialPaths
from luxor_ai import AsyncClient

from luxor_harbor import LuxorEnvironment

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("LUXOR_API_KEY"), reason="LUXOR_API_KEY not set"),
]

# A real Terminal-Bench 2.0 image.
TB2_IMAGE = "alexgshaw/break-filter-js-from-html:20251031"
# Not from Docker Hub, whose anonymous pull limit all US Luxor VMs share.
PYTHON_IMAGE = "public.ecr.aws/docker/library/python:3.12-slim"

# Every behavior tested on both must not depend on which one a trial gets.
both_runtimes = pytest.mark.parametrize("runtime", ["native", "docker"])


def make_env(
    tmp_path: Path,
    name: str,
    *,
    dockerfile: str | None = None,
    compose: str | None = None,
    network_policy: NetworkPolicy | None = None,
    phase_network_policies: list[NetworkPolicy] = (),
    runtime: str = "auto",
    **config,
) -> LuxorEnvironment:
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    if dockerfile:
        (env_dir / "Dockerfile").write_text(dockerfile)
    if compose:
        (env_dir / "docker-compose.yaml").write_text(compose)
    trial_paths = TrialPaths(tmp_path / "trial")
    trial_paths.mkdir()
    return LuxorEnvironment(
        environment_dir=env_dir,
        environment_name=name,
        session_id=f"live-{name}-{runtime}",
        trial_paths=trial_paths,
        task_env_config=EnvironmentConfig(cpus=1, memory_mb=2048, **config),
        network_policy=network_policy,
        phase_network_policies=phase_network_policies,
        max_duration_sec=1800,
        runtime=runtime,
    )


async def assert_terminated(session_id: str) -> None:
    sessions = await AsyncClient().list(tags=["harbor"], include_terminated=True)
    states = {s.info.id: s.info.state for s in sessions}
    assert states.get(session_id) in {"TERMINATING", "TERMINATED"}


@both_runtimes
async def test_prebuilt_image_lifecycle_and_transfers(tmp_path, runtime):
    env = make_env(tmp_path, "prebuilt", docker_image=TB2_IMAGE, runtime=runtime)
    await env.start(force_build=False)
    session_id = env._sandbox.id
    assert (env._native is not None) == (runtime == "native")
    try:
        result = await env.exec("pwd && id -u")
        assert result.return_code == 0
        assert result.stdout.split() == ["/app", "0"]

        result = await env.exec("echo $GREETING", env={"GREETING": "hi"}, cwd="/tmp")
        assert result.stdout.strip() == "hi"

        local_dir = tmp_path / "upload"
        (local_dir / "nested").mkdir(parents=True)
        (local_dir / "nested" / "run.sh").write_text("#!/bin/sh\necho ran\n")
        (local_dir / "nested" / "run.sh").chmod(0o755)
        await env.upload_dir(local_dir, "/opt/harbor-test")
        result = await env.exec("/opt/harbor-test/nested/run.sh")
        assert result.stdout.strip() == "ran"

        await env.exec("mkdir -p /logs/out && echo result > /logs/out/a.txt")
        download = tmp_path / "download"
        await env.download_dir("/logs/out", download)
        assert (download / "a.txt").read_text().strip() == "result"

        await env.download_file("/logs/out/a.txt", tmp_path / "single.txt")
        assert (tmp_path / "single.txt").read_text().strip() == "result"

        assert await env.is_dir("/opt/harbor-test")
        assert await env.is_file("/opt/harbor-test/nested/run.sh")
    finally:
        await env.stop(delete=True)
    await assert_terminated(session_id)


@both_runtimes
async def test_exec_reports_failures_like_docker(tmp_path, runtime):
    env = make_env(tmp_path, "exec", docker_image=PYTHON_IMAGE, runtime=runtime)
    await env.start(force_build=False)
    try:
        result = await env.exec("echo out; echo err >&2; exit 3")
        assert (result.stdout, result.stderr, result.return_code) == ("out\n", "err\n", 3)
        assert (await env.exec("kill -9 $$")).return_code == 137
        assert (await env.exec("kill -TERM $$")).return_code == 143
        assert (await env.exec("pwd", cwd="/missing")).return_code != 0
        assert (await env.exec("echo a >/dev/stderr; echo b >/dev/stderr")).stderr == "a\nb\n"
        assert len((await env.exec("head -c 20000000 /dev/zero | tr '\\0' x")).stdout) == 20_000_000
        # No WORKDIR in the image.
        assert (await env.exec("pwd")).stdout.strip() == "/"
        assert (await env.exec("cat /proc/sys/vm/overcommit_memory")).stdout.strip() == "1"
    finally:
        await env.stop(delete=True)


@both_runtimes
async def test_background_process_outlives_the_command_that_started_it(tmp_path, runtime):
    env = make_env(tmp_path, "background", docker_image=PYTHON_IMAGE, runtime=runtime)
    await env.start(force_build=False)
    try:
        started = time.monotonic()
        result = await env.exec("python3 -u -m http.server 8000 & echo started", timeout_sec=30)
        assert time.monotonic() - started < 15
        assert (result.return_code, "started" in result.stdout) == (0, True)
        # Each request makes the server write to the output the command left it.
        fetch = "import urllib.request as u; print(u.urlopen('http://localhost:8000').status)"
        for _ in range(3):
            result = await env.exec(f'sleep 1; python3 -c "{fetch}"')
            assert result.stdout.strip() == "200"
    finally:
        await env.stop(delete=True)


@both_runtimes
async def test_users_by_name_and_id(tmp_path, runtime):
    env = make_env(tmp_path, "users", docker_image=PYTHON_IMAGE, runtime=runtime)
    await env.start(force_build=False)
    try:
        await env.exec("useradd -m -u 1500 agent")

        async def ids(user):
            result = await env.exec("id -u; id -g; echo $HOME; pwd", user=user)
            return result.stdout.split()

        assert await ids(None) == ["0", "0", "/root", "/"]
        assert await ids("root") == ["0", "0", "/root", "/"]
        assert await ids("agent") == ["1500", "1500", "/home/agent", "/"]
        assert await ids(1500) == ["1500", "1500", "/home/agent", "/"]
        assert await ids(4242) == ["4242", "0", "/", "/"]
        assert await ids("4242:4343") == ["4242", "4343", "/", "/"]
        missing = await env.exec("true", user="ghost")
        assert missing.return_code != 0
        assert "unable to find user ghost" in missing.stderr
        with env.with_default_user("agent"):
            assert (await env.exec("whoami")).stdout.strip() == "agent"
    finally:
        await env.stop(delete=True)


@both_runtimes
async def test_file_transfer_edge_cases(tmp_path, runtime):
    env = make_env(tmp_path, "files", docker_image=PYTHON_IMAGE, runtime=runtime)
    await env.start(force_build=False)
    script = tmp_path / "run.sh"
    script.write_text("#!/bin/sh\necho new\n")
    script.chmod(0o755)
    try:
        # Replaces a read-only file, keeps the exec bit, and creates parent directories.
        await env.exec("mkdir /work; echo old > /work/run.sh; chmod 400 /work/run.sh")
        for target in ("/work/run.sh", "/new/dir/with space/run.sh"):
            await env.upload_file(script, target)
            assert (await env.exec(f"'{target}'")).stdout == "new\n"

        tree = tmp_path / "tree"
        (tree / "empty").mkdir(parents=True)
        (tree / "blob").write_bytes(os.urandom(40 << 20))
        (tree / "link").symlink_to("blob")
        await env.upload_dir(tree, "/tree")
        result = await env.exec("cd /tree && ls -d empty && readlink link && sha256sum < blob")
        assert result.stdout.split()[:2] == ["empty", "blob"]
        await env.download_dir("/tree", tmp_path / "back")
        assert (tmp_path / "back" / "blob").read_bytes() == (tree / "blob").read_bytes()
        assert (tmp_path / "back" / "empty").is_dir()

        # Files only their owner can read still come back.
        await env.exec("useradd agent; echo s > /tmp/s; chown agent /tmp/s; chmod 600 /tmp/s")
        await env.download_file("/tmp/s", tmp_path / "s")
        assert (tmp_path / "s").read_text() == "s\n"
        with pytest.raises(Exception, match="(?i)no such file|could not find"):
            await env.download_file("/missing", tmp_path / "missing")
        assert not (tmp_path / "missing").exists()
        with pytest.raises(RuntimeError):
            await env.download_dir("/missing", tmp_path / "missing-dir")
    finally:
        await env.stop(delete=True)


@both_runtimes
async def test_image_entrypoint_runs(tmp_path, runtime):
    # Its entrypoint, `tini -g -- ...`, only stays up because of the keepalive command.
    env = make_env(
        tmp_path,
        "entrypoint",
        docker_image="quay.io/jupyter/minimal-notebook:latest",
        runtime=runtime,
    )
    await env.start(force_build=False)
    try:
        assert (await env.exec("whoami; pwd")).stdout.split() == ["jovyan", "/home/jovyan"]
        result = await env.exec("sleep 1; cat /proc/[0-9]*/cmdline | tr '\\0' ' '")
        assert re.search(r"tini -g -- .*sh -c sleep infinity", result.stdout)
        # Harbor makes its log directories writable for the image's non-root user.
        await env.ensure_dirs(["/logs/agent"])
        assert (await env.exec("touch /logs/agent/x")).return_code == 0
    finally:
        await env.stop(delete=True)


async def test_native_survives_killing_every_process(tmp_path):
    env = make_env(tmp_path, "killall", docker_image=PYTHON_IMAGE, runtime="native")
    await env.start(force_build=False)
    try:
        assert (await env.exec("kill -9 -1")).return_code == 137
        assert (await env.exec("echo alive")).stdout.strip() == "alive"
    finally:
        await env.stop(delete=True)


async def test_auto_runs_unbootable_images_in_docker(tmp_path):
    # Amazon Linux has no tar, which native file transfers need.
    env = make_env(tmp_path, "fallback", docker_image="public.ecr.aws/amazonlinux/amazonlinux:2023")
    await env.start(force_build=False)
    try:
        assert env._native is None
        await env.upload_file(Path(__file__), "/opt/test.py")
        assert (await env.exec("test -s /opt/test.py")).return_code == 0
    finally:
        await env.stop(delete=True)


async def test_missing_image_fails_fast_without_a_vm(tmp_path):
    env = make_env(tmp_path, "missing", docker_image="library/alpine:no-such-tag")
    started = time.monotonic()
    with pytest.raises(SandboxBuildFailedError, match="was not found"):
        await env.start(force_build=False)
    assert time.monotonic() - started < 15
    assert env._sandbox is None


DOCKERFILE = f"""FROM {PYTHON_IMAGE}
ENV GREETING="hello world" PATH="/opt/tool/bin:${{PATH}}"
RUN useradd -m -u 1500 agent && mkdir -p /opt/tool/bin
WORKDIR /app
COPY . .
COPY --chown=agent:agent tool.sh /opt/tool/bin/tool
RUN echo "$(whoami) $(pwd)" > /built
USER agent
WORKDIR /home/agent/work
CMD ["python3", "-c", "raise SystemExit(3)"]
"""


@both_runtimes
async def test_dockerfile_task_is_built(tmp_path, runtime):
    env = make_env(tmp_path, "dockerfile", dockerfile=DOCKERFILE, runtime=runtime)
    tool = tmp_path / "environment" / "tool.sh"
    tool.write_text("#!/bin/sh\necho $GREETING\n")
    tool.chmod(0o755)
    await env.start(force_build=False)
    try:
        assert (env._native is not None) == (runtime == "native")
        result = await env.exec("whoami; pwd; tool; cat /built; stat -c %U:%a /app/tool.sh")
        assert result.stdout.splitlines() == [
            "agent",
            "/home/agent/work",
            "hello world",
            "root /app",
            "root:755",
        ]
        # Harbor replaces the image's CMD.
        result = await env.exec("grep -l 'Exit(3)' /proc/[0-9]*/cmdline | wc -l; ls /run")
        assert "template-runtime" not in result.stdout
    finally:
        await env.stop(delete=True)


@both_runtimes
async def test_failed_dockerfile_build_shows_its_output(tmp_path, runtime):
    env = make_env(
        tmp_path,
        "broken",
        dockerfile=f"FROM {PYTHON_IMAGE}\nRUN echo the-reason >&2; exit 3\n",
        runtime=runtime,
    )
    with pytest.raises(SandboxBuildFailedError, match="the-reason"):
        await env.start(force_build=False)
    await env.stop(delete=True)


@both_runtimes
async def test_exec_timeout_raises(tmp_path, runtime):
    env = make_env(tmp_path, "timeout", docker_image=TB2_IMAGE, runtime=runtime)
    await env.start(force_build=False)
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            await env.exec("sleep 30", timeout_sec=3)
    finally:
        await env.stop(delete=True)


async def test_network_policy_switches_at_runtime(tmp_path):
    no_network = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    env = make_env(tmp_path, "network", docker_image=PYTHON_IMAGE, network_policy=no_network)
    probe = "python3 -c \"import urllib.request as u; u.urlopen('https://pypi.org', timeout=5)\""
    await env.start(force_build=False)
    try:
        assert (await env.exec(probe)).return_code != 0
        await env.set_network_policy(NetworkPolicy(network_mode=NetworkMode.PUBLIC))
        assert (await env.exec(probe)).return_code == 0
        await env.set_network_policy(no_network)
        assert (await env.exec(probe)).return_code != 0
    finally:
        await env.stop(delete=True)


async def test_allowlist_is_enforced_and_switches_at_runtime(tmp_path):
    allow = NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["example.com"])
    public = NetworkPolicy(network_mode=NetworkMode.PUBLIC)
    no_network = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    env = make_env(
        tmp_path,
        "allowlist",
        docker_image=PYTHON_IMAGE,
        network_policy=allow,
        phase_network_policies=[public, no_network],
        workdir="/app",
    )

    async def status(url: str) -> str:
        result = await env.exec(
            f"python3 -c \"import urllib.request as u; u.urlopen('{url}', timeout=5)\""
        )
        return "reachable" if result.return_code == 0 else "blocked"

    await env.start(force_build=False)
    session_id = env._sandbox.id
    try:
        assert await status("https://example.com") == "reachable"
        assert await status("https://pypi.org") == "blocked"
        assert (await env.exec("pwd")).stdout.strip() == "/app"
        await env.set_network_policy(public)
        assert await status("https://pypi.org") == "reachable"
        await env.set_network_policy(no_network)
        assert await status("https://example.com") == "blocked"
        await env.set_network_policy(allow)
        assert await status("https://example.com") == "reachable"
        assert await status("https://pypi.org") == "blocked"
    finally:
        await env.stop(delete=True)
    await assert_terminated(session_id)


async def test_compose_policies_cover_services_without_own_networking(tmp_path):
    allow = NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["example.com"])
    public = NetworkPolicy(network_mode=NetworkMode.PUBLIC)
    no_network = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    helper = f"    image: {PYTHON_IMAGE}\n    command: [sleep, infinity]\n"
    env = make_env(
        tmp_path,
        "compose-allowlist",
        compose=f"services:\n  helper:\n{helper}  open:\n{helper}    networks: [default]\n",
        docker_image=PYTHON_IMAGE,
        network_policy=allow,
        phase_network_policies=[public, no_network, allow],
    )
    fetch = "python3 -c \"import urllib.request as u; u.urlopen('{}', timeout=5)\""

    async def status(url: str, service: str = "main") -> str:
        command = fetch.format(url)
        if service == "main":
            result = await env.exec(command)
        else:
            result = await env.service_exec(command, service=service, timeout_sec=30)
        return "reachable" if result.return_code == 0 else "blocked"

    await env.start(force_build=False)
    session_id = env._sandbox.id
    try:
        assert await status("https://example.com") == "reachable"
        assert await status("https://pypi.org") == "blocked"
        assert await status("https://pypi.org", "helper") == "blocked"
        assert await status("https://pypi.org", "open") == "reachable"
        await env.set_network_policy(public)
        assert await status("https://pypi.org") == "reachable"
        assert await status("https://pypi.org", "helper") == "reachable"
        await env.set_network_policy(no_network)
        assert await status("https://example.com") == "blocked"
        assert await status("https://example.com", "helper") == "blocked"
        assert await status("https://example.com", "open") == "reachable"
        await env.set_network_policy(allow)
        assert await status("https://pypi.org", "helper") == "blocked"
    finally:
        await env.stop(delete=True)
    await assert_terminated(session_id)

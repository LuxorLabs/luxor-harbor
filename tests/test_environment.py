import asyncio
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
from harbor.environments.base import ServiceOperationsUnsupportedError
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.paths import TrialPaths

import luxor_harbor
import luxor_harbor.environment as luxor_env
from luxor_harbor import LuxorEnvironment, egress

VM_HOME = "/home/vmuser"
HARBOR_DIR = f"{VM_HOME}/.harbor"
XFER_DIR = f"{HARBOR_DIR}/xfer"
BUILD_DIR = f"{HARBOR_DIR}/build"
COMPOSE_DIR = f"{HARBOR_DIR}/compose"
COMPOSE_PROJECT_DIR = f"{HARBOR_DIR}/environment"

COMPOSE_YAML = """services:
  main:
    depends_on: [api]
  api:
    image: python:3.12-slim
"""


@dataclass
class FakeResult:
    exit_code: int = 0
    stdout_text: str = ""
    stderr_text: str = ""
    timed_out: bool = False


class FakeFs:
    def __init__(self):
        self.uploads: list[tuple[str, str]] = []

    async def upload(self, local_path, remote_path):
        self.uploads.append((str(local_path), remote_path))

    async def download(self, remote_path, local_path):
        Path(local_path).write_text("downloaded")


class FakeSandbox:
    created: list["FakeSandbox"] = []
    create_kwargs: dict = {}
    create_delay: float = 0
    # Optional argv -> FakeResult handler for sandboxes created afterwards.
    results = None

    def __init__(self):
        self.id = "sess-1"
        self.calls: list[dict] = []
        self.fs = FakeFs()
        self.closed = False
        self.result_for = FakeSandbox.results or (lambda argv: FakeResult())

    @classmethod
    async def create(cls, **kwargs):
        cls.create_kwargs = kwargs
        if cls.create_delay:
            await asyncio.sleep(cls.create_delay)
        sandbox = cls()
        cls.created.append(sandbox)
        return sandbox

    async def wait_ready(self, timeout):
        pass

    async def exec(self, *argv, timeout, privileged, env=None, **options):
        self.calls.append(
            {"argv": list(argv), "timeout": timeout, "privileged": privileged, "env": env} | options
        )
        if not privileged and "$HOME" in argv[-1]:
            return FakeResult(stdout_text=f"{VM_HOME}/.harbor")
        return self.result_for(list(argv))

    async def close_if_open(self):
        self.closed = True

    def argvs(self) -> list[list[str]]:
        return [call["argv"] for call in self.calls]


@pytest.fixture(autouse=True)
def fake_sandbox(monkeypatch):
    FakeSandbox.created = []
    FakeSandbox.create_kwargs = {}
    FakeSandbox.create_delay = 0
    monkeypatch.setattr(luxor_env, "AsyncSandbox", FakeSandbox)


def make_env(
    tmp_path: Path,
    *,
    dockerfile: str | None = "FROM ubuntu:24.04\n",
    compose: bool | str = False,
    network_policy: NetworkPolicy | None = None,
    phase_network_policies: list[NetworkPolicy] = (),
    persistent_env: dict[str, str] | None = None,
    env_kwargs: dict | None = None,
    env_dir_name: str = "environment",
    **config,
) -> LuxorEnvironment:
    env_dir = tmp_path / env_dir_name
    env_dir.mkdir(parents=True)
    if dockerfile is not None:
        (env_dir / "Dockerfile").write_text(dockerfile)
    if compose:
        text = compose if isinstance(compose, str) else COMPOSE_YAML
        (env_dir / "docker-compose.yaml").write_text(text)
    trial_paths = TrialPaths(tmp_path / "trial")
    trial_paths.mkdir()
    return LuxorEnvironment(
        environment_dir=env_dir,
        environment_name="My Task",
        session_id="my-task__abc123__env",
        trial_paths=trial_paths,
        task_env_config=EnvironmentConfig(**config),
        network_policy=network_policy,
        phase_network_policies=phase_network_policies,
        persistent_env=persistent_env,
        # These tests cover Docker in the VM; test_native.py covers the rest.
        **{"runtime": "docker"} | (env_kwargs or {}),
    )


async def started(env: LuxorEnvironment, force_build: bool = False) -> FakeSandbox:
    await env.start(force_build=force_build)
    return FakeSandbox.created[-1]


def test_vm_resources_follow_task(tmp_path):
    env = make_env(tmp_path, cpus=3, memory_mb=256, storage_mb=30 * 1024)
    assert env._vm_cpus() == 3
    assert env._vm_memory_mb() == luxor_env.VM_MIN_MEMORY_MB
    assert env._vm_disk_gb() == 30 + luxor_env.IMAGE_DISK_HEADROOM_GB


@pytest.mark.parametrize(("cpus", "cores"), [(0.5, 1), (2.5, 3)])
async def test_fractional_cpus_round_up_to_whole_cores(tmp_path, cpus, cores):
    env = make_env(tmp_path, cpus=cpus)
    await started(env)
    assert FakeSandbox.create_kwargs["cpu_cores"] == cores


def test_vm_disk_has_a_floor_and_can_be_overridden(tmp_path):
    assert make_env(tmp_path / "a", storage_mb=1024)._vm_disk_gb() == luxor_env.DEFAULT_DISK_GB
    env = make_env(tmp_path / "b", env_kwargs={"disk_size_gb": 50})
    assert env._vm_disk_gb() == 50


def test_oversized_task_is_rejected_rather_than_shrunk(tmp_path):
    with pytest.raises(ValueError, match="at most 16"):
        make_env(tmp_path, cpus=32)._vm_cpus()


def test_package_exports_the_environment():
    assert luxor_harbor.LuxorEnvironment is LuxorEnvironment
    assert LuxorEnvironment.type() == "luxor"


PREFLIGHT_ERROR = re.escape(
    "Luxor requires LUXOR_API_KEY (or LUXOR_AUTH_TOKEN) holding a key that "
    "starts with lx_ or tk_. Create one at https://luxor.ai/docs/account/api-keys."
)


def clear_auth_env(monkeypatch):
    for name in luxor_env._AUTH_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def run_preflight():
    EnvironmentFactory.run_preflight(
        type=None, import_path="luxor_harbor:LuxorEnvironment", kwargs={"runtime": "native"}
    )


def test_preflight_validates_options_before_checking_credentials(monkeypatch):
    clear_auth_env(monkeypatch)
    parsed = []
    monkeypatch.setattr(LuxorEnvironment, "parse_options", parsed.append)
    with pytest.raises(SystemExit, match=PREFLIGHT_ERROR):
        run_preflight()
    assert parsed == [{"runtime": "native"}]


def test_preflight_requires_api_key(monkeypatch):
    clear_auth_env(monkeypatch)
    with pytest.raises(SystemExit, match=PREFLIGHT_ERROR):
        run_preflight()
    monkeypatch.setenv("LUXOR_API_KEY", "lx_test")
    run_preflight()


def test_preflight_rejects_unprefixed_luxor_api_key(monkeypatch):
    clear_auth_env(monkeypatch)
    monkeypatch.setenv("LUXOR_API_KEY", "not-a-sandbox-key")
    with pytest.raises(SystemExit, match=PREFLIGHT_ERROR):
        run_preflight()


@pytest.mark.parametrize("var", ["LUXOR_API_KEY", "LUXOR_AUTH_TOKEN"])
def test_preflight_accepts_luxor_credentials(monkeypatch, var):
    clear_auth_env(monkeypatch)
    monkeypatch.setenv(var, "lx_test")
    run_preflight()


@pytest.mark.parametrize("var", ["TENKI_API_KEY", "TENKI_AUTH_TOKEN"])
def test_legacy_credential_variables_are_ignored(monkeypatch, var):
    clear_auth_env(monkeypatch)
    monkeypatch.setenv(var, "tk_legacy")
    assert luxor_env._env_credential() is None
    with pytest.raises(SystemExit, match=PREFLIGHT_ERROR):
        run_preflight()


def test_credential_precedence(monkeypatch):
    clear_auth_env(monkeypatch)
    monkeypatch.setenv("LUXOR_API_KEY", "lx_key")
    assert luxor_env._env_credential() == "lx_key"
    monkeypatch.setenv("LUXOR_AUTH_TOKEN", "token")
    assert luxor_env._env_credential() == "token"


@pytest.mark.parametrize("value", ["lx_key", "tk_key", "  lx_key\n"])
def test_luxor_api_key_with_known_prefix_is_used(monkeypatch, value):
    clear_auth_env(monkeypatch)
    monkeypatch.setenv("LUXOR_API_KEY", value)
    assert luxor_env._env_credential() == value.strip()
    run_preflight()


@pytest.mark.parametrize("value", ["pool-key-123", "   "])
def test_unprefixed_luxor_api_key_alone_is_missing(monkeypatch, value):
    clear_auth_env(monkeypatch)
    monkeypatch.setenv("LUXOR_API_KEY", value)
    with pytest.raises(SystemExit, match=PREFLIGHT_ERROR):
        run_preflight()


@pytest.mark.parametrize("var", ["LUXOR_AUTH_TOKEN", "LUXOR_API_KEY"])
def test_whitespace_only_credential_is_missing(monkeypatch, var):
    clear_auth_env(monkeypatch)
    monkeypatch.setenv(var, "  \n")
    assert luxor_env._env_credential() is None
    with pytest.raises(SystemExit, match=PREFLIGHT_ERROR):
        run_preflight()


def test_whitespace_only_credential_falls_through(monkeypatch):
    clear_auth_env(monkeypatch)
    monkeypatch.setenv("LUXOR_AUTH_TOKEN", "   ")
    monkeypatch.setenv("LUXOR_API_KEY", " lx_key ")
    assert luxor_env._env_credential() == "lx_key"


def test_luxor_auth_token_is_not_prefix_checked(monkeypatch):
    clear_auth_env(monkeypatch)
    monkeypatch.setenv("LUXOR_AUTH_TOKEN", "eyJ.jwt")
    assert luxor_env._env_credential() == "eyJ.jwt"


async def test_prebuilt_image_is_pulled_not_built(tmp_path):
    env = make_env(
        tmp_path,
        docker_image="alexgshaw/task:1",
        cpus=1,
        memory_mb=2048,
    )
    sandbox = await started(env)

    argvs = sandbox.argvs()
    assert ["docker", "pull", "-q", "alexgshaw/task:1"] in argvs
    assert not any(argv[:2] == ["docker", "build"] for argv in argvs)
    run = next(argv for argv in argvs if argv[:2] == ["docker", "run"])
    assert run[-4:] == ["alexgshaw/task:1", "sh", "-c", "sleep infinity"]
    assert FakeSandbox.create_kwargs["cpu_cores"] == 1
    assert FakeSandbox.create_kwargs["memory_mb"] == 2048
    assert FakeSandbox.create_kwargs["tags"][0] == "harbor"
    assert FakeSandbox.create_kwargs["name"] == "my-task-abc123-env"


async def test_dockerfile_task_is_built_in_the_vm(tmp_path):
    env = make_env(tmp_path)
    sandbox = await started(env)

    build = next(argv for argv in sandbox.argvs() if argv[:2] == ["docker", "build"])
    assert build == ["docker", "build", "-t", "hb__my-task", BUILD_DIR]
    run = next(argv for argv in sandbox.argvs() if argv[:2] == ["docker", "run"])
    assert "hb__my-task" in run


async def test_force_build_ignores_prebuilt_image(tmp_path):
    env = make_env(tmp_path, docker_image="alexgshaw/task:1")
    sandbox = await started(env, force_build=True)
    assert any(argv[:2] == ["docker", "build"] for argv in sandbox.argvs())


async def test_no_network_detaches_the_container(tmp_path):
    env = make_env(tmp_path, network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
    sandbox = await started(env)
    assert ["docker", "network", "disconnect", "bridge", "main"] in sandbox.argvs()


async def test_exec_runs_in_the_container_as_root_on_the_vm(tmp_path):
    env = make_env(tmp_path, workdir="/app", persistent_env={"A": "1"})
    sandbox = await started(env)
    sandbox.calls.clear()

    await env.exec("echo hi", env={"B": "2"}, user="agent", timeout_sec=5)

    call = sandbox.calls[-1]
    assert call["argv"] == [
        "docker", "exec", "-w", "/app", "-e", "A=1", "-e", "B=2", "-u", "agent",
        "main", "bash", "-c", "echo hi",
    ]  # fmt: skip
    assert call["timeout"] == 5
    assert call["privileged"] is True


async def test_missing_workdir_is_created_from_the_root(tmp_path):
    env = make_env(tmp_path, workdir="/app")
    sandbox = await started(env)
    mkdir = next(argv for argv in sandbox.argvs() if "/app" in argv[-1] and "mkdir" in argv[-1])
    assert mkdir[:4] == ["docker", "exec", "-w", "/"]


async def test_exec_without_timeout_uses_session_budget(tmp_path):
    env = make_env(tmp_path, env_kwargs={"max_duration_sec": 900})
    sandbox = await started(env)
    await env.exec("true")
    assert sandbox.calls[-1]["timeout"] == 900


async def test_exec_timeout_raises(tmp_path):
    env = make_env(tmp_path)
    sandbox = await started(env)
    sandbox.result_for = lambda argv: FakeResult(exit_code=-1, timed_out=True)
    with pytest.raises(RuntimeError, match="timed out"):
        await env.exec("sleep 100", timeout_sec=1)


async def test_upload_file_stages_under_the_vm_users_home(tmp_path):
    env = make_env(tmp_path)
    sandbox = await started(env)
    local = tmp_path / "file.txt"
    local.write_text("x")

    await env.upload_file(local, "/app/file.txt")

    _, staged = sandbox.fs.uploads[-1]
    assert staged.startswith(XFER_DIR + "/")
    script = sandbox.argvs()[-1][-1]
    assert f"docker cp {staged} main:/app/file.txt" in script


async def test_work_dirs_live_under_the_home_the_vm_reports(tmp_path):
    env = make_env(tmp_path)
    sandbox = await started(env)
    setup = sandbox.calls[0]
    assert setup["privileged"] is False
    assert 'mkdir -p "$d/xfer" "$d/build"' in setup["argv"][-1]
    assert env._xfer_dir == XFER_DIR


@pytest.mark.parametrize("stdout", ["", "  \n", "relative/.harbor", "/home/a/.harbor\n/x"])
async def test_start_rejects_an_invalid_work_dir(tmp_path, monkeypatch, stdout):
    async def reply(self, *argv, timeout, privileged, env=None):
        return FakeResult(stdout_text=stdout)

    monkeypatch.setattr(FakeSandbox, "exec", reply)
    with pytest.raises(RuntimeError, match="invalid work directory"):
        await started(make_env(tmp_path))


async def test_stop_terminates_only_when_deleting(tmp_path):
    env = make_env(tmp_path)
    sandbox = await started(env)
    await env.stop(delete=False)
    assert not sandbox.closed
    await env.stop(delete=True)
    assert sandbox.closed


async def test_cancelled_create_keeps_handle_for_cleanup(tmp_path):
    FakeSandbox.create_delay = 0.05
    env = make_env(tmp_path)
    task = asyncio.create_task(env.start(force_build=False))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await env.stop(delete=True)
    assert FakeSandbox.created[-1].closed


async def test_snapshot_comes_from_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv(luxor_env.SNAPSHOT_ENV_VAR, "snap-1")
    await started(make_env(tmp_path / "a"))
    assert FakeSandbox.create_kwargs["snapshot_id"] == "snap-1"

    await started(make_env(tmp_path / "b", env_kwargs={"image": "acme/base"}))
    assert "snapshot_id" not in FakeSandbox.create_kwargs
    assert FakeSandbox.create_kwargs["image"] == "acme/base"


# ── Docker Compose tasks ─────────────────────────────────────────────────

LOG_MOUNTS = [
    {"type": "bind", "source": "/local/trial/agent", "target": "/logs/agent"},
    {"type": "bind", "source": "/local/trial/verifier", "target": "/logs/verifier"},
]


def compose_calls(sandbox: FakeSandbox) -> list[dict]:
    return [call for call in sandbox.calls if call["argv"][:2] == ["docker", "compose"]]


def compose_files(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == "-f"]


def compose_subcommand(argv: list[str]) -> list[str]:
    i = 2
    while i < len(argv) and argv[i] in ("--project-name", "--project-directory", "-f"):
        i += 2
    return argv[i:]


def compose_subcommands(sandbox: FakeSandbox) -> list[list[str]]:
    return [compose_subcommand(call["argv"]) for call in compose_calls(sandbox)]


def shell_scripts(sandbox: FakeSandbox) -> list[str]:
    return [argv[2] for argv in sandbox.argvs() if argv[:2] == ["bash", "-c"]]


def project_file(name: str) -> str:
    return f"{COMPOSE_PROJECT_DIR}/{name}"


def harbor_file(name: str) -> str:
    return f"{COMPOSE_DIR}/{name}"


def test_single_container_tasks_do_not_claim_compose(tmp_path):
    env = make_env(tmp_path)
    assert env.capabilities.docker_compose is False
    assert env._compose is None


async def test_single_container_rejects_sidecar_operations(tmp_path):
    env = make_env(tmp_path)
    await started(env)
    with pytest.raises(ServiceOperationsUnsupportedError):
        await env.service_exec("true", service="api")


def test_compose_task_is_accepted_without_dockerfile(tmp_path):
    env = make_env(tmp_path, dockerfile=None, compose=True)
    assert env.capabilities.docker_compose is True
    assert env._uses_compose


async def test_compose_start_sequence(tmp_path):
    env = make_env(
        tmp_path,
        compose=True,
        env_kwargs={"auto_mounts": LOG_MOUNTS},
        env={"TASK_SECRET": "s3cret"},
    )
    sandbox = await started(env)

    assert luxor_env.COMPOSE_BOOTSTRAP in shell_scripts(sandbox)
    assert [sub[0] for sub in compose_subcommands(sandbox)][:3] == ["build", "up", "exec"]
    assert compose_subcommands(sandbox)[1] == ["up", "--detach"]
    assert compose_subcommands(sandbox)[2] == ["exec", "-T", "main", "true"]
    assert not any(argv[:2] in (["docker", "build"], ["docker", "run"]) for argv in sandbox.argvs())

    scripts = shell_scripts(sandbox)
    bootstrap = scripts.index(luxor_env.COMPOSE_BOOTSTRAP)
    staged = [
        i
        for i, script in enumerate(scripts)
        if script.startswith("mkdir -p ") and "tar -xf" in script
    ]
    assert len(staged) == 2 and all(i > bootstrap for i in staged)
    assert f"-C {COMPOSE_DIR};" in scripts[staged[0]]
    assert f"-C {COMPOSE_PROJECT_DIR};" in scripts[staged[1]]
    assert "mkdir -p /logs/agent /logs/verifier && chmod 777 /logs/agent /logs/verifier" in scripts

    build = compose_calls(sandbox)[0]
    assert build["argv"][2:6] == [
        "--project-name", "harbor", "--project-directory", COMPOSE_PROJECT_DIR,
    ]  # fmt: skip
    assert build["env"]["CONTEXT_DIR"] == COMPOSE_PROJECT_DIR
    assert build["env"]["MAIN_IMAGE_NAME"] == "hb__my-task"
    assert build["env"]["TASK_SECRET"] == "s3cret"
    assert build["env"]["HOST_VERIFIER_LOGS_PATH"] == "/logs/verifier"
    assert build["timeout"] == 600


async def test_compose_stages_harbor_files(tmp_path, monkeypatch):
    packed: dict[str, dict[str, str]] = {}
    real_stage = luxor_env.LuxorEnvironment._stage_dir_archive

    async def capture(self, source_dir):
        packed[str(source_dir)] = {
            p.name: p.read_text() for p in Path(source_dir).iterdir() if p.is_file()
        }
        return await real_stage(self, source_dir)

    monkeypatch.setattr(luxor_env.LuxorEnvironment, "_stage_dir_archive", capture)
    extra = tmp_path / "extra.yaml"
    extra.write_text("services: {}\n")
    env = make_env(
        tmp_path / "t",
        compose=True,
        cpus=2,
        memory_mb=2048,
        env={"TASK_SECRET": "s3cret"},
        env_kwargs={"auto_mounts": LOG_MOUNTS, "extra_docker_compose": [extra]},
    )
    await started(env)

    harbor_files = next(files for files in packed.values() if "docker-compose-build.yaml" in files)
    assert set(harbor_files) == {
        "docker-compose-build.yaml",
        "docker-compose-prebuilt.yaml",
        "docker-compose-extra-0.yaml",
        "docker-compose-resources.json",
        "docker-compose-mounts.json",
        "docker-compose-environment.json",
    }
    mounts = json.loads(harbor_files["docker-compose-mounts.json"])["services"]["main"]["volumes"]
    assert [(m["source"], m["target"]) for m in mounts] == [
        ("/logs/agent", "/logs/agent"),
        ("/logs/verifier", "/logs/verifier"),
    ]
    resources = json.loads(harbor_files["docker-compose-resources.json"])["services"]["main"]
    assert resources == {"cpus": 2.0, "mem_limit": "2048m"}
    environment = json.loads(harbor_files["docker-compose-environment.json"])
    assert environment["services"]["main"]["environment"] == {"TASK_SECRET": "s3cret"}


async def test_compose_file_order(tmp_path):
    extras = []
    for name in ("one.yaml", "two.yaml"):
        extras.append(tmp_path / name)
        extras[-1].write_text("services: {}\n")
    env = make_env(tmp_path / "t", compose=True, env_kwargs={"extra_docker_compose": extras})
    sandbox = await started(env)

    assert compose_files(compose_calls(sandbox)[0]["argv"]) == [
        harbor_file("docker-compose-resources.json"),
        harbor_file("docker-compose-build.yaml"),
        harbor_file("docker-compose-mounts.json"),
        project_file("docker-compose.yaml"),
        harbor_file("docker-compose-extra-0.yaml"),
        harbor_file("docker-compose-extra-1.yaml"),
        harbor_file("docker-compose-environment.json"),
    ]


async def test_compose_prebuilt_image_uses_prebuilt_template(tmp_path):
    env = make_env(tmp_path, dockerfile=None, compose=True, docker_image="acme/task:1")
    sandbox = await started(env)
    build = compose_calls(sandbox)[0]
    assert harbor_file("docker-compose-prebuilt.yaml") in compose_files(build["argv"])
    assert build["env"]["PREBUILT_IMAGE_NAME"] == "acme/task:1"


async def test_extra_compose_turns_a_dockerfile_task_into_a_stack(tmp_path):
    extra = tmp_path / "extra.yaml"
    extra.write_text("services: {}\n")
    env = make_env(tmp_path / "t", env_kwargs={"extra_docker_compose": [extra]})
    assert env.capabilities.docker_compose is True
    sandbox = await started(env)

    files = compose_files(compose_calls(sandbox)[0]["argv"])
    assert project_file("docker-compose.yaml") not in files
    assert harbor_file("docker-compose-extra-0.yaml") in files


async def test_verifier_compose_definition_runs_as_a_stack(tmp_path):
    env = make_env(
        tmp_path,
        compose=True,
        env_dir_name="tests",
        env_kwargs={"enable_environment_dir_upload": False},
    )
    sandbox = await started(env)
    assert compose_subcommands(sandbox)[0] == ["build"]
    assert project_file("docker-compose.yaml") in compose_files(compose_calls(sandbox)[0]["argv"])


async def test_uploaded_files_keep_their_mode(tmp_path):
    local = tmp_path / "run.sh"
    local.write_text("x")
    local.chmod(0o755)
    for compose in (False, True):
        env = make_env(tmp_path / str(compose), compose=compose)
        sandbox = await started(env)
        await env.upload_file(local, "/opt/run.sh")
        staged = sandbox.fs.uploads[-1][1]
        assert any(script.startswith(f"chmod 755 {staged} ") for script in shell_scripts(sandbox))


def use_results(monkeypatch, result_for) -> None:
    monkeypatch.setattr(FakeSandbox, "results", result_for)


async def test_compose_build_failure_is_a_build_error(tmp_path, monkeypatch):
    def result_for(argv):
        if argv[:2] == ["docker", "compose"] and compose_subcommand(argv) == ["build"]:
            return FakeResult(exit_code=1, stderr_text="no such file")
        return FakeResult()

    use_results(monkeypatch, result_for)
    with pytest.raises(luxor_env.SandboxBuildFailedError, match="no such file"):
        await make_env(tmp_path, compose=True).start(force_build=False)


async def test_compose_exec_targets_main(tmp_path):
    env = make_env(tmp_path, compose=True, workdir="/app", persistent_env={"A": "1"})
    sandbox = await started(env)
    sandbox.calls.clear()

    await env.exec("echo hi", env={"B": "2"}, user="agent", timeout_sec=5)

    call = sandbox.calls[-1]
    assert compose_subcommand(call["argv"]) == [
        "exec", "-T", "-w", "/app", "-e", "A=1", "-e", "B=2", "-u", "agent",
        "main", "bash", "-c", "echo hi",
    ]  # fmt: skip
    assert call["timeout"] == 5
    assert call["privileged"] is True


async def test_compose_service_exec_targets_sidecar(tmp_path):
    env = make_env(tmp_path, compose=True, workdir="/app", persistent_env={"A": "1"})
    sandbox = await started(env)
    sandbox.calls.clear()

    await env.service_exec("cat /var/log/api.log", service="api", timeout_sec=30)

    assert compose_subcommand(sandbox.calls[-1]["argv"]) == [
        "exec", "-T", "api", "sh", "-c", "cat /var/log/api.log",
    ]  # fmt: skip


async def test_compose_upload_file_goes_through_the_vm(tmp_path):
    env = make_env(tmp_path, compose=True)
    sandbox = await started(env)
    sandbox.calls.clear()
    local = tmp_path / "file.txt"
    local.write_text("x")

    await env.upload_file(local, "/app/file.txt")

    _, staged = sandbox.fs.uploads[-1]
    assert staged.startswith(XFER_DIR + "/")
    move = sandbox.argvs()[0][-1]
    host_temp = move.split()[-1]
    assert move.startswith(f"chmod 644 {staged} && mkdir -p /tmp && mv -f {staged}")
    assert compose_subcommand(sandbox.argvs()[1]) == ["cp", host_temp, "main:/app/file.txt"]
    assert sandbox.argvs()[2][-1] == f"rm -f {host_temp}"


async def test_compose_upload_dir_extracts_on_the_vm(tmp_path):
    env = make_env(tmp_path, compose=True)
    sandbox = await started(env)
    sandbox.calls.clear()
    local = tmp_path / "solution"
    local.mkdir()
    (local / "solve.sh").write_text("true")

    await env.upload_dir(local, "/solution")

    extract = sandbox.argvs()[0][-1]
    host_temp = extract.split()[2]
    assert "tar -xf" in extract
    assert compose_subcommand(sandbox.argvs()[1]) == ["cp", f"{host_temp}/.", "main:/solution"]


async def test_compose_log_downloads_read_the_vm_bind_mount(tmp_path):
    env = make_env(tmp_path, compose=True, env_kwargs={"auto_mounts": LOG_MOUNTS})
    sandbox = await started(env)
    sandbox.calls.clear()

    await env.download_file("/logs/verifier/reward.txt", tmp_path / "out" / "reward.txt")

    assert not compose_calls(sandbox)
    assert sandbox.argvs()[0][-1].startswith("cp /logs/verifier/reward.txt " + XFER_DIR)
    assert (tmp_path / "out" / "reward.txt").read_text() == "downloaded"


async def test_compose_sidecar_download_uses_compose_cp(tmp_path):
    env = make_env(tmp_path, compose=True, env_kwargs={"auto_mounts": LOG_MOUNTS})
    sandbox = await started(env)
    sandbox.calls.clear()

    await env.service_download_file("/var/log/api.log", tmp_path / "api.log", service="api")

    cp = compose_subcommand(compose_calls(sandbox)[0]["argv"])
    assert cp[:2] == ["cp", "api:/var/log/api.log"]
    assert cp[2].startswith("/tmp/harbor_")


async def test_compose_stop_service(tmp_path):
    env = make_env(tmp_path, compose=True)
    sandbox = await started(env)
    await env.stop_service("main")
    assert compose_subcommand(sandbox.argvs()[-1]) == ["stop", "main"]


async def test_compose_no_network_runs_behind_the_egress_sidecar(tmp_path):
    no_network = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    env = make_env(
        tmp_path, compose=True, network_policy=no_network, phase_network_policies=[no_network]
    )
    assert env.capabilities.network_allowlist
    sandbox = await started(env)

    build = compose_calls(sandbox)[0]
    assert compose_files(build["argv"])[-2:] == [
        harbor_file("docker-compose-egress-control.yaml"),
        harbor_file("docker-compose-egress-control-services.json"),
    ]
    assert build["env"]["EGRESS_CONTROL_INITIAL_NETWORK_MODE"] == "no-network"
    assert ["up", "--detach", "--wait"] in compose_subcommands(sandbox)
    assert not any(argv[:2] == ["docker", "network"] for argv in sandbox.argvs())
    assert not any(argv[:2] == ["docker", "run"] for argv in sandbox.argvs())


async def test_compose_no_network_and_public_switch_through_the_sidecar(tmp_path):
    no_network = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    public = NetworkPolicy(network_mode=NetworkMode.PUBLIC)
    env = make_env(
        tmp_path, compose=True, network_policy=no_network, phase_network_policies=[public]
    )
    sandbox = await started(env)

    await env.set_network_policy(public)
    await env.set_network_policy(no_network)
    assert [compose_subcommand(argv) for argv in sandbox.argvs()[-2:]] == [
        ["exec", "-T", "harbor-docker-egress-control-sidecar", "network-policy", "allow-all"],
        ["exec", "-T", SIDECAR, "network-policy", "allow", "127.0.0.1/32"],
    ]


async def test_compose_public_start_with_an_offline_phase_probes_the_kernel(tmp_path):
    no_network = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    env = make_env(tmp_path, compose=True, phase_network_policies=[no_network])
    sandbox = await started(env)

    argvs = sandbox.argvs()
    up = next(argv for argv in argvs if compose_subcommand(argv)[:1] == ["up"])
    assert argvs.index(egress.kernel_probe_argv()) < argvs.index(up)
    assert compose_calls(sandbox)[0]["env"]["EGRESS_CONTROL_INITIAL_NETWORK_MODE"] == "public"


async def test_always_public_compose_runs_without_the_sidecar(tmp_path):
    env = make_env(tmp_path, compose=True, phase_network_policies=[PUBLIC])
    assert not env.capabilities.network_allowlist
    assert not env.capabilities.disable_internet
    assert not env.capabilities.dynamic_network_policy
    sandbox = await started(env)

    assert egress.ensure_image_script() not in shell_scripts(sandbox)
    assert ["up", "--detach"] in compose_subcommands(sandbox)
    assert not any("egress" in path for path in compose_files(compose_calls(sandbox)[0]["argv"]))
    sandbox.calls.clear()
    await env.set_network_policy(PUBLIC)
    with pytest.raises(ValueError, match="no-network' is not supported"):
        await env.set_network_policy(NO_NETWORK)
    assert sandbox.calls == []


def test_compose_bootstrap_installs_the_plugin():
    assert "docker-compose-v2" in luxor_env.DOCKER_BOOTSTRAP
    assert "docker compose version" in luxor_env.COMPOSE_BOOTSTRAP
    assert "docker-compose-v2" in luxor_env.COMPOSE_BOOTSTRAP


async def test_single_container_start_skips_compose_bootstrap(tmp_path):
    sandbox = await started(make_env(tmp_path))
    assert luxor_env.COMPOSE_BOOTSTRAP not in shell_scripts(sandbox)


# ── Network allowlists ──────────────────────────────────────────────────

PUBLIC = NetworkPolicy(network_mode=NetworkMode.PUBLIC)
NO_NETWORK = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
READY_CHECK = ["bash", "-c", egress.ready_check_script()]


def allowlist(*hosts: str) -> NetworkPolicy:
    return NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=list(hosts))


def docker_runs(sandbox: FakeSandbox) -> list[list[str]]:
    return [argv for argv in sandbox.argvs() if argv[:2] == ["docker", "run"]]


async def test_allowlist_starts_main_behind_the_egress_sidecar(tmp_path):
    env = make_env(tmp_path, network_policy=allowlist("example.com", "1.1.1.0/24"))
    assert env.capabilities.network_allowlist
    sandbox = await started(env)

    assert egress.ensure_image_script() in shell_scripts(sandbox)
    # The sidecar's own startup loads the rules, so no separate probe.
    assert egress.kernel_probe_argv() not in sandbox.argvs()
    sidecar, main = docker_runs(sandbox)
    assert sidecar == [
        "docker", "run", "-d", "--name", "harbor-docker-egress-control-sidecar", "--init",
        "--cap-add", "NET_ADMIN", "--cap-add", "NET_RAW",
        "-e", "EGRESS_CONTROL_INITIAL_NETWORK_MODE=allowlist",
        "-e", "EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS=example.com 1.1.1.0/24",
        "--entrypoint", "/opt/egress-sidecar/entrypoint.sh",
        egress.sidecar_image(),
    ]  # fmt: skip
    assert main == [
        "docker", "run", "-d", "--name", "main",
        "--network", "container:harbor-docker-egress-control-sidecar", "--cap-drop", "NET_RAW",
        "hb__my-task", "sh", "-c", "sleep infinity",
    ]  # fmt: skip
    argvs = sandbox.argvs()
    assert argvs.index(READY_CHECK) < argvs.index(main)
    assert not any(argv[:3] == ["docker", "network", "disconnect"] for argv in argvs)


async def test_allowlist_in_a_later_phase_probes_the_kernel_first(tmp_path):
    env = make_env(tmp_path, network_policy=PUBLIC, phase_network_policies=[allowlist("pypi.org")])
    assert env.capabilities.network_allowlist
    sandbox = await started(env)

    argvs = sandbox.argvs()
    sidecar = docker_runs(sandbox)[1]
    assert argvs.index(egress.kernel_probe_argv()) < argvs.index(sidecar)
    assert "EGRESS_CONTROL_INITIAL_NETWORK_MODE=public" in sidecar
    assert "EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS=" in sidecar


def test_kernel_probe_loads_the_sidecar_ruleset_without_network():
    assert egress.kernel_probe_argv() == [
        "docker", "run", "--rm", "--network", "none", "--cap-add", "NET_ADMIN",
        "--entrypoint", "network-policy", egress.sidecar_image(), "deny-all",
    ]  # fmt: skip


async def test_failed_kernel_probe_stops_before_the_task_runs(tmp_path, monkeypatch):
    def result_for(argv):
        if argv == egress.kernel_probe_argv():
            return FakeResult(exit_code=1, stderr_text="Error: Could not process rule")
        return FakeResult()

    use_results(monkeypatch, result_for)
    env = make_env(
        tmp_path,
        docker_image="python:3.12-slim",
        phase_network_policies=[allowlist("x.org")],
    )
    with pytest.raises(RuntimeError, match="cannot enforce network allowlists.*Could not"):
        await env.start(force_build=False)
    argvs = FakeSandbox.created[-1].argvs()
    assert not any(argv[:2] == ["docker", "pull"] for argv in argvs)
    assert docker_runs(FakeSandbox.created[-1]) == [egress.kernel_probe_argv()]


@pytest.mark.parametrize(
    ("policy", "command"),
    [
        (PUBLIC, ["allow-all"]),
        (NO_NETWORK, ["allow", "127.0.0.1/32"]),
        (allowlist(), ["allow", "127.0.0.1/32"]),
        (allowlist("pypi.org", "*.github.com", "1.1.1.1"),
         ["allow", "pypi.org", "*.github.com", "1.1.1.1"]),
    ],
)  # fmt: skip
async def test_every_mode_switches_through_the_sidecar(tmp_path, policy, command):
    env = make_env(tmp_path, network_policy=allowlist("example.com"))
    sandbox = await started(env)
    sandbox.calls.clear()

    await env.set_network_policy(policy)

    assert sandbox.argvs() == [
        ["docker", "exec", "harbor-docker-egress-control-sidecar", "network-policy", *command]
    ]
    assert env.network_policy == policy


async def test_failed_policy_switch_raises_and_keeps_the_old_policy(tmp_path):
    start_policy = allowlist("example.com")
    env = make_env(tmp_path, network_policy=start_policy)
    sandbox = await started(env)
    sandbox.result_for = lambda argv: FakeResult(exit_code=1, stderr_text="nft: boom")
    with pytest.raises(RuntimeError, match="nft: boom"):
        await env.set_network_policy(PUBLIC)
    assert env.network_policy == start_policy


async def test_public_and_no_network_tasks_skip_the_sidecar(tmp_path):
    env = make_env(tmp_path, network_policy=NO_NETWORK, phase_network_policies=[PUBLIC])
    assert not env.capabilities.network_allowlist
    sandbox = await started(env)

    assert len(docker_runs(sandbox)) == 1
    assert egress.ensure_image_script() not in shell_scripts(sandbox)
    assert ["docker", "network", "disconnect", "bridge", "main"] in sandbox.argvs()
    with pytest.raises(ValueError, match="allowlist"):
        await env.set_network_policy(allowlist("example.com"))


@pytest.mark.parametrize("host", ["2606:4700:4700::1111", "2606:4700::/32"])
@pytest.mark.parametrize("compose", [False, True])
def test_ipv6_allowlist_entries_are_rejected_before_start(tmp_path, host, compose):
    with pytest.raises(ValueError, match="IPv6"):
        make_env(tmp_path, compose=compose, network_policy=allowlist("example.com", host))
    assert not FakeSandbox.created


@pytest.mark.parametrize(
    "entry", ["pypi.org evil.com", "pypi.org\nevil.com", "", "https://pypi.org", "2606:4700::1"]
)
def test_unsafe_allowlist_entries_never_reach_the_sidecar(entry):
    policy = allowlist("example.com", entry)
    with pytest.raises(ValueError, match="allowed_hosts entry"):
        egress.run_sidecar_argv(policy)
    with pytest.raises(ValueError, match="allowed_hosts entry"):
        egress.policy_command(policy)


def test_allowlist_entries_are_normalized_like_harbor_does():
    policy = allowlist("PyPI.org.", "*.GitHub.com", "10.0.0.0/8")
    assert egress.allowed_hosts(policy) == ["pypi.org", "*.github.com", "10.0.0.0/8"]


async def test_switch_to_an_unsafe_allowlist_fails_before_any_command(tmp_path):
    env = make_env(tmp_path, network_policy=allowlist("example.com"))
    sandbox = await started(env)
    sandbox.calls.clear()
    with pytest.raises(ValueError, match="allowed_hosts entry"):
        await env.set_network_policy(allowlist("pypi.org evil.com"))
    assert sandbox.calls == []


async def test_sidecar_that_stops_fails_the_start_with_its_logs(tmp_path, monkeypatch):
    def result_for(argv):
        if argv == READY_CHECK:
            return FakeResult(exit_code=2)
        if argv == egress.logs_argv():
            return FakeResult(stdout_text="Error: Could not process rule")
        return FakeResult()

    use_results(monkeypatch, result_for)
    env = make_env(tmp_path, network_policy=allowlist("x.org"))
    with pytest.raises(RuntimeError, match="stopped before.*Could not process rule"):
        await env.start(force_build=False)
    sandbox = FakeSandbox.created[-1]
    assert sandbox.argvs().count(READY_CHECK) == 1
    assert len(docker_runs(sandbox)) == 1


async def test_sidecar_ready_wait_stops_at_its_deadline(tmp_path, monkeypatch):
    checks = []

    def result_for(argv):
        if argv == READY_CHECK:
            checks.append(argv)
            time.sleep(0.1)
            return FakeResult(exit_code=1)
        return FakeResult()

    use_results(monkeypatch, result_for)
    monkeypatch.setattr(egress, "SIDECAR_READY_TIMEOUT_SEC", 0.3)
    monkeypatch.setattr(egress, "SIDECAR_READY_POLL_SEC", 0.05)
    env = make_env(tmp_path, network_policy=allowlist("x.org"))

    started_at = time.monotonic()
    with pytest.raises(RuntimeError, match="not ready in time"):
        await env.start(force_build=False)
    # One slow check past the deadline at most, however long each check takes.
    assert time.monotonic() - started_at < 0.3 + 0.1 + 0.05 + 0.2
    assert 2 <= len(checks) <= 3
    sandbox = FakeSandbox.created[-1]
    assert egress.logs_argv() in sandbox.argvs()
    timeouts = {call["timeout"] for call in sandbox.calls if call["argv"] == READY_CHECK}
    assert timeouts == {egress.SIDECAR_READY_CHECK_TIMEOUT_SEC}


async def test_hung_ready_check_still_ends_with_the_sidecar_logs(tmp_path, monkeypatch):
    def result_for(argv):
        if argv == READY_CHECK:
            time.sleep(0.1)
            return FakeResult(timed_out=True)
        if argv == egress.logs_argv():
            return FakeResult(stdout_text="gost: listening")
        return FakeResult()

    use_results(monkeypatch, result_for)
    monkeypatch.setattr(egress, "SIDECAR_READY_TIMEOUT_SEC", 0.15)
    monkeypatch.setattr(egress, "SIDECAR_READY_POLL_SEC", 0.01)
    env = make_env(tmp_path, network_policy=allowlist("x.org"))
    with pytest.raises(RuntimeError, match="not ready in time.*gost: listening"):
        await env.start(force_build=False)


async def test_exec_and_transfers_target_main_behind_the_sidecar(tmp_path):
    env = make_env(tmp_path, workdir="/app", network_policy=allowlist("x.org"))
    sandbox = await started(env)
    sandbox.calls.clear()

    await env.exec("id", user="agent")
    local = tmp_path / "f.txt"
    local.write_text("x")
    await env.upload_file(local, "/app/f.txt")

    exec_argv, upload_argv = sandbox.argvs()
    assert exec_argv == ["docker", "exec", "-w", "/app", "-u", "agent", "main", "bash", "-c", "id"]
    assert " main:/app/f.txt" in upload_argv[-1]


def test_sidecar_image_tag_follows_the_build_context(tmp_path):
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    first = egress.sidecar_image(tmp_path)
    assert first == egress.sidecar_image.__wrapped__(tmp_path)
    (tmp_path / "Dockerfile").write_text("FROM busybox\n")
    assert egress.sidecar_image.__wrapped__(tmp_path) != first


def test_ensure_image_script_skips_the_build_when_the_image_exists():
    script = egress.ensure_image_script()
    first_line = script.splitlines()[0]
    assert first_line == f"docker image inspect {egress.sidecar_image()} >/dev/null 2>&1 && exit 0"
    assert f"docker build -q -t {egress.sidecar_image()} " in script
    # Root-owned files under the VM user's home would break trials started from a prepare snapshot.
    assert "$HOME" not in script
    assert luxor_env.HARBOR_DIR_NAME not in script


# ── Compose tasks with an allowlist ─────────────────────────────────────

SIDECAR = "harbor-docker-egress-control-sidecar"
MIXED_NETWORKING_COMPOSE = """services:
  main:
    depends_on: [api]
  api:
    image: python:3.12-slim
  db:
    image: postgres:16
    networks: [default]
  tool:
    image: busybox
    network_mode: host
  late:
    image: busybox
"""


def capture_staged(monkeypatch) -> dict[str, dict[str, str]]:
    packed: dict[str, dict[str, str]] = {}
    real_stage = luxor_env.LuxorEnvironment._stage_dir_archive

    async def capture(self, source_dir):
        packed[str(source_dir)] = {
            p.name: p.read_text() for p in Path(source_dir).iterdir() if p.is_file()
        }
        return await real_stage(self, source_dir)

    monkeypatch.setattr(luxor_env.LuxorEnvironment, "_stage_dir_archive", capture)
    return packed


def staged_harbor_files(packed: dict[str, dict[str, str]]) -> dict[str, str]:
    return next(files for files in packed.values() if "docker-compose-build.yaml" in files)


def test_compose_allowlist_is_accepted(tmp_path):
    env = make_env(tmp_path, compose=True, network_policy=allowlist("pypi.org"))
    assert env.capabilities.docker_compose
    assert env.capabilities.network_allowlist
    assert env.capabilities.network_allowlist_wildcard_hostnames
    assert not env.capabilities.network_allowlist_ipv6_addresses


async def test_compose_allowlist_file_order(tmp_path):
    extra = tmp_path / "extra.yaml"
    extra.write_text("services: {}\n")
    env = make_env(
        tmp_path / "t",
        compose=True,
        network_policy=NO_NETWORK,
        phase_network_policies=[allowlist("pypi.org"), NO_NETWORK],
        env_kwargs={"extra_docker_compose": [extra]},
    )
    sandbox = await started(env)

    files = compose_files(compose_calls(sandbox)[0]["argv"])
    assert files == [
        harbor_file("docker-compose-resources.json"),
        harbor_file("docker-compose-build.yaml"),
        harbor_file("docker-compose-mounts.json"),
        project_file("docker-compose.yaml"),
        harbor_file("docker-compose-extra-0.yaml"),
        harbor_file("docker-compose-environment.json"),
        harbor_file("docker-compose-egress-control.yaml"),
        harbor_file("docker-compose-egress-control-services.json"),
    ]
    # Every compose command, policy switches included, sees the same files.
    await env.set_network_policy(allowlist("pypi.org"))
    assert compose_files(sandbox.argvs()[-1]) == files


async def test_compose_allowlist_routes_services_without_own_networking(tmp_path, monkeypatch):
    packed = capture_staged(monkeypatch)
    extra = tmp_path / "extra.yaml"
    # A later file that gives a service its own networking takes it out of the sidecar.
    extra.write_text("services:\n  late:\n    networks: [default]\n  extra_svc:\n    image: x\n")
    env = make_env(
        tmp_path / "t",
        compose=MIXED_NETWORKING_COMPOSE,
        network_policy=allowlist("pypi.org"),
        env_kwargs={"extra_docker_compose": [extra]},
    )
    await started(env)

    harbor_files = staged_harbor_files(packed)
    assert "docker-compose-no-network.yaml" not in harbor_files
    assert harbor_files["docker-compose-egress-control.yaml"] == (
        luxor_env.COMPOSE_EGRESS_CONTROL_PATH.read_text()
    )
    override = json.loads(harbor_files["docker-compose-egress-control-services.json"])
    routed = {
        "network_mode": f"service:{SIDECAR}",
        "depends_on": {SIDECAR: {"condition": "service_healthy"}},
        "cap_drop": ["NET_RAW"],
    }
    assert override["services"] == {
        "main": routed,
        "api": routed,
        "extra_svc": routed,
        SIDECAR: {"environment": {"EGRESS_CONTROL_INTERNAL_HOSTS": "db tool late"}},
    }


@pytest.mark.parametrize(
    ("mode", "compose", "expected"),
    [
        (NetworkMode.ALLOWLIST, False, True),
        (NetworkMode.ALLOWLIST, True, True),
        (NetworkMode.NO_NETWORK, False, False),
        (NetworkMode.NO_NETWORK, True, True),
        (NetworkMode.PUBLIC, True, False),
    ],
)
def test_sidecar_is_required_like_harbor_docker_for_compose(mode, compose, expected):
    policy = (
        allowlist("x.org") if mode == NetworkMode.ALLOWLIST else NetworkPolicy(network_mode=mode)
    )
    assert egress.requires_sidecar([PUBLIC, policy], compose=compose) is expected


def test_controlled_services_follow_harbor(tmp_path):
    assert list(egress.service_overrides([])) == ["main"]
    own = tmp_path / "own.yaml"
    own.write_text("services:\n  main:\n    network_mode: host\n  helper:\n    networks: [a]\n")
    assert list(egress.service_overrides([own])) == []
    odd = tmp_path / "odd.yaml"
    odd.write_text(f"services:\n  {SIDECAR}:\n    image: x\n  helper: null\n")
    assert list(egress.service_overrides([odd])) == ["helper", "main"]
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    assert list(egress.service_overrides([empty])) == ["main"]


async def test_compose_allowlist_without_routed_services_skips_the_override(tmp_path, monkeypatch):
    packed = capture_staged(monkeypatch)
    env = make_env(
        tmp_path,
        compose="services:\n  main:\n    networks: [default]\n",
        network_policy=allowlist("pypi.org"),
    )
    sandbox = await started(env)

    files = compose_files(compose_calls(sandbox)[0]["argv"])
    assert files[-1] == harbor_file("docker-compose-egress-control.yaml")
    assert "docker-compose-egress-control-services.json" not in staged_harbor_files(packed)


async def test_compose_allowlist_env_vars(tmp_path):
    env = make_env(
        tmp_path,
        compose=True,
        network_policy=allowlist("PyPI.org", "*.github.com", "1.1.1.1"),
        env={"EGRESS_CONTROL_INITIAL_NETWORK_MODE": "public"},
    )
    sandbox = await started(env)

    build_env = compose_calls(sandbox)[0]["env"]
    assert build_env["EGRESS_CONTROL_SIDECAR_IMAGE_NAME"] == egress.sidecar_image()
    # Task env cannot loosen the sidecar's starting policy.
    assert build_env["EGRESS_CONTROL_INITIAL_NETWORK_MODE"] == "allowlist"
    assert build_env["EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS"] == "pypi.org *.github.com 1.1.1.1"


async def test_compose_without_allowlist_has_no_egress_env_vars(tmp_path):
    sandbox = await started(make_env(tmp_path, compose=True))
    build_env = compose_calls(sandbox)[0]["env"]
    assert not [key for key in build_env if key.startswith("EGRESS_CONTROL_")]


async def test_compose_allowlist_start_sequence(tmp_path):
    env = make_env(
        tmp_path,
        compose=True,
        network_policy=NO_NETWORK,
        phase_network_policies=[allowlist("pypi.org"), PUBLIC],
    )
    sandbox = await started(env)

    scripts = shell_scripts(sandbox)
    assert scripts.index(egress.ensure_image_script()) < scripts.index(luxor_env.COMPOSE_BOOTSTRAP)
    assert compose_subcommands(sandbox)[:3] == [
        ["build"],
        ["up", "--detach", "--wait"],
        ["exec", "-T", "main", "true"],
    ]
    # Starts deny-all through the sidecar, which proves the kernel.
    assert egress.kernel_probe_argv() not in sandbox.argvs()
    assert not any(argv[:2] == ["docker", "network"] for argv in sandbox.argvs())
    assert not any(argv[:2] == ["docker", "run"] for argv in sandbox.argvs())


async def test_compose_allowlist_from_public_probes_the_kernel(tmp_path):
    env = make_env(tmp_path, compose=True, phase_network_policies=[allowlist("pypi.org"), PUBLIC])
    sandbox = await started(env)
    argvs = sandbox.argvs()
    up = next(argv for argv in argvs if compose_subcommand(argv)[:1] == ["up"])
    assert argvs.index(egress.kernel_probe_argv()) < argvs.index(up)


@pytest.mark.parametrize(
    ("policy", "command"),
    [
        (PUBLIC, ["allow-all"]),
        (NO_NETWORK, ["allow", "127.0.0.1/32"]),
        (allowlist(), ["allow", "127.0.0.1/32"]),
        (allowlist("pypi.org", "*.github.com"), ["allow", "pypi.org", "*.github.com"]),
    ],
)
async def test_compose_policy_switches_run_in_the_sidecar_service(tmp_path, policy, command):
    env = make_env(tmp_path, compose=True, network_policy=allowlist("example.com"))
    sandbox = await started(env)
    sandbox.calls.clear()

    await env.set_network_policy(policy)

    (argv,) = sandbox.argvs()
    assert compose_subcommand(argv) == ["exec", "-T", SIDECAR, "network-policy", *command]
    assert env.network_policy == policy


async def test_compose_failed_policy_switch_keeps_the_old_policy(tmp_path):
    start_policy = allowlist("example.com")
    env = make_env(tmp_path, compose=True, network_policy=start_policy)
    sandbox = await started(env)
    sandbox.result_for = lambda argv: FakeResult(exit_code=1, stderr_text="nft: boom")
    with pytest.raises(RuntimeError, match="nft: boom"):
        await env.set_network_policy(NO_NETWORK)
    assert env.network_policy == start_policy


async def test_compose_up_failure_reports_the_sidecar_logs(tmp_path, monkeypatch):
    def result_for(argv):
        if argv[:2] == ["docker", "compose"]:
            sub = compose_subcommand(argv)
            if sub[:1] == ["up"]:
                return FakeResult(exit_code=1, stderr_text=f"container {SIDECAR} is unhealthy")
            if sub[:1] == ["logs"]:
                assert sub == ["logs", "--no-color", "--tail", "50", SIDECAR]
                return FakeResult(stdout_text="Error: Could not process rule")
        return FakeResult()

    use_results(monkeypatch, result_for)
    env = make_env(tmp_path, compose=True, network_policy=allowlist("x.org"))
    with pytest.raises(RuntimeError, match="(?s)unhealthy.*Could not process rule"):
        await env.start(force_build=False)

import asyncio
import json
import shlex
import subprocess
import tarfile
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from harbor.environments.base import ExecResult, SandboxBuildFailedError
from harbor.models.task.config import NetworkMode, NetworkPolicy
from luxor_ai import (
    CapacityUnavailableError,
    CommandTimeoutError,
    ContainerImageNotReadyError,
    ContainerImagePullFailedError,
    ContainerImageTooLargeError,
    InvalidStateError,
    QuotaExceededError,
    RateLimitedError,
    RegistryImageNotFoundError,
    SandboxError,
    SessionTerminatedError,
    TemplateBuildFailedError,
    TemplateExistsError,
    TemplateNotFoundError,
    TemplateRuntimeFailedError,
    UnavailableError,
    WaitReadyFailedError,
)
from test_environment import (  # noqa: F401
    COMPOSE_YAML,
    FakeResult,
    FakeSandbox,
    fake_sandbox,
    make_env,
)

import luxor_harbor.environment as luxor_env
from luxor_harbor import cli, dockerfile
from luxor_harbor.dockerfile import template_dockerfile, template_name
from luxor_harbor.native import (
    ENTRYPOINT_SCRIPT,
    EXEC_SCRIPT,
    GuestAccount,
    UnknownUserError,
    _packed,
    resolve_account,
    uses_reserved_port,
)

IMAGE = "acme/task:1"
CREDENTIAL = "01a2bd22-423f-7e6e-8edc-b0121a0464a5"
PASSWD = "root:x:0:0:root:/root:/bin/bash\nagent:x:1000:1001::/home/agent:/bin/sh\n"
GROUP = "root:x:0:\nagent:x:1001:\nstaff:x:50:agent\n"


# ── A VM booted from the image ───────────────────────────────────────────


class NativeFs:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.users: list[str] = []

    async def write_stream(self, path, chunks, *, mode, user):
        self.users.append(user)
        self.files[path] = b"".join([chunk async for chunk in chunks])

    async def read_stream(self, path, *, user):
        self.users.append(user)
        if path not in self.files:
            raise SandboxError(f"open {path}: no such file or directory")
        yield self.files[path]


class NativeVM(FakeSandbox):
    """Answers the commands NativeContainer sends to a VM booted from an image."""

    runtime: dict | None = {"working_dir": "/app"}
    tar = "/usr/bin/tar"
    ready_error: Exception | None = None

    def __init__(self):
        super().__init__()
        self.fs = NativeFs()
        self.guest_pid = "920"
        self.outcomes: list[Exception | FakeResult] = []

    async def wait_ready(self, timeout):
        self.ready_timeout = timeout
        if self.ready_error:
            raise self.ready_error

    async def exec(self, *argv, timeout, privileged, env=None, user=None, cwd=None):
        self.calls.append(
            {"argv": list(argv), "privileged": privileged, "env": env, "user": user, "cwd": cwd}
        )
        script = argv[2]
        if "overcommit_memory" in script:
            runtime = "" if self.runtime is None else json.dumps(self.runtime)
            return FakeResult(stdout_text=f"{self.guest_pid}\n{self.tar}\n/root\n{runtime}")
        if script == 'echo "$PPID"':
            return FakeResult(stdout_text=f"{self.guest_pid}\n")
        if script.startswith("cat /etc/"):
            return FakeResult(stdout_text=PASSWD if "passwd" in script else GROUP)
        if script == EXEC_SCRIPT and self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return FakeResult()

    def commands(self) -> list[dict]:
        """The calls that run a Harbor command: argv[4] is its directory, argv[6] its text."""
        return [call for call in self.calls if call["argv"][2] == EXEC_SCRIPT]


class Luxor:
    """Creates native or Docker VMs, failing native creates with *errors* first."""

    def __init__(self, errors=(), vm=NativeVM):
        self.errors = list(errors)
        self.vm = vm
        self.fail_docker = False
        self.created: list[dict] = []
        self.sandboxes: list[FakeSandbox] = []

    async def create(self, **kwargs):
        native = kwargs["metadata"]["harbor_runtime"] == "native"
        self.created.append(kwargs)
        if (native or self.fail_docker) and self.errors:
            raise self.errors.pop(0)
        sandbox = self.vm() if native else FakeSandbox()
        self.sandboxes.append(sandbox)
        return sandbox

    def kinds(self) -> list[str]:
        return [str(kwargs["metadata"]["harbor_runtime"]) for kwargs in self.created]


class Builds:
    """Stands in for AsyncClient, whose builds finish or raise *error*."""

    def __init__(self, error: Exception | None = None):
        self.error = error
        self.waits: list[tuple[str, float]] = []
        self.client_kwargs: list[dict] = []

    def __call__(self, **kwargs):
        self.client_kwargs.append(kwargs)
        self.templates = self
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def wait_build(self, build_id, *, timeout):
        self.waits.append((build_id, timeout))
        if self.error:
            raise self.error

    async def list(self, *, tags):
        return []


def use(monkeypatch, luxor: Luxor, builds: Builds | None = None) -> Luxor:
    monkeypatch.setattr(luxor_env, "AsyncSandbox", luxor)
    monkeypatch.setattr(luxor_env, "AsyncClient", builds or Builds())
    monkeypatch.setattr(luxor_env, "FIND_DELAYS_SEC", (0, 0, 0))
    return luxor


def native_env(tmp_path, *, runtime="auto", env_kwargs=None, **config):
    config.setdefault("docker_image", IMAGE)
    return make_env(
        tmp_path,
        dockerfile=config.pop("dockerfile", None),
        env_kwargs={"runtime": runtime} | (env_kwargs or {}),
        **config,
    )


async def booted(tmp_path, monkeypatch, vm=NativeVM, **config):
    luxor = use(monkeypatch, Luxor(vm=vm))
    env = native_env(tmp_path, **config)
    await env.start(force_build=False)
    return env, luxor.sandboxes[-1]


def not_ready(build_id="build-1"):
    return ContainerImageNotReadyError("IMAGE_NOT_READY", build_id)


# ── Choosing a runtime ───────────────────────────────────────────────────


async def test_prepared_image_boots_as_the_vm(tmp_path, monkeypatch):
    luxor = use(monkeypatch, Luxor())
    env = native_env(tmp_path, cpus=2, memory_mb=2048, storage_mb=10240)
    await env.start(force_build=False)

    [kwargs] = luxor.created
    assert kwargs["container_image"].ref == IMAGE
    assert kwargs["container_image"].fail_if_not_ready
    assert (kwargs["cpu_cores"], kwargs["memory_mb"]) == (2, 2048)
    assert kwargs["disk_size_gb"] == 20
    assert kwargs["tags"][0] == "harbor"
    assert kwargs["metadata"]["harbor_runtime"] == "native"
    assert not any("docker" in str(argv) for argv in luxor.sandboxes[0].argvs())


def test_native_disk_fits_the_task_and_the_image(tmp_path):
    def disk(name, **kwargs):
        return native_env(tmp_path / name, **kwargs)._vm_disk_gb(native=True)

    assert disk("default") == 20
    assert disk("task", storage_mb=30 * 1024) == 40
    assert disk("override", env_kwargs={"disk_size_gb": 15}) == 15
    with pytest.raises(ValueError, match="at most 100 GB"):
        disk("huge", storage_mb=95 * 1024)


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"compose": COMPOSE_YAML}, "Docker Compose"),
        (
            {"network_policy": NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)},
            "no-network and allowlist",
        ),
        (
            {
                "phase_network_policies": [
                    NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["a.com"])
                ]
            },
            "no-network and allowlist",
        ),
        ({"env_kwargs": {"snapshot_id": "snap-1"}}, "choose a VM to run Docker in"),
    ],
)
async def test_tasks_that_need_docker(tmp_path, monkeypatch, kwargs, reason):
    luxor = use(monkeypatch, Luxor())
    await native_env(tmp_path / "auto", **kwargs).start(force_build=False)
    assert luxor.kinds() == ["docker"]

    with pytest.raises(ValueError, match=reason):
        native_env(tmp_path / "native", runtime="native", **kwargs)


@pytest.mark.parametrize(
    ("path", "text", "reserved"),
    [
        ("instruction.md", "Host it over SSH at git@localhost:/git/project.", True),
        ("tests/test.sh", "curl localhost:22\n", True),
        ("steps/one/instruction.md", "Start sshd.", True),
        ("environment/Dockerfile", "FROM x\nRUN apt-get install -y openssh-server\n", True),
        ("environment/Dockerfile", "FROM x\nEXPOSE 80 22\n", True),
        ("instruction.md", "Listen on port 2222 or 8022. Clone git@github.com:a/b.", False),
        ("solution/solve.sh", "service ssh start", True),
        ("tests/test.sh", "git clone ssh://git@localhost/repo", True),
        ("tests/test.sh", "curl 127.0.0.1:7681", True),
        ("instruction.md", "Clone ssh://git@github.com/a/b.", False),
        ("tests/test.py", "postgresql://postgres:pw@localhost:5432/db", False),
        ("tests/test.py", "postgres://me@localhost/db", False),
        ("tests/data.csv", "id,7681,x", False),
        ("instruction.md", "The terminal runs on 7681.", True),
        ("instruction.md", "Connect to localhost 7681.", True),
        ("tests/test.sh", "webterm -p 7681 &", True),
        ("environment/Dockerfile", "FROM x\nRUN apt-get install -y ttyd\n", True),
        ("instruction.md", "Due on 22 March; run mkdir -p 2200.", False),
    ],
)
def test_uses_reserved_port(tmp_path, path, text, reserved):
    (tmp_path / "environment").mkdir()
    (tmp_path / "task.toml").touch()
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / path).write_text(text)
    assert uses_reserved_port(tmp_path / "environment") == reserved


def test_uses_reserved_port_only_reads_task_directories(tmp_path):
    (tmp_path / "environment").mkdir()
    (tmp_path / "instruction.md").write_text("Start sshd.")
    assert not uses_reserved_port(tmp_path / "environment")


async def test_ssh_server_tasks_run_in_docker(tmp_path, monkeypatch, caplog):
    luxor = use(monkeypatch, Luxor())
    dockerfile = "FROM x\nRUN apt-get install -y openssh-server\n"
    with caplog.at_level("INFO"):
        await native_env(tmp_path / "a", dockerfile=dockerfile).start(force_build=False)
        assert "Running this task in Docker: it seems to run an SSH server" in caplog.text
        env = native_env(tmp_path / "b", dockerfile=dockerfile, runtime="native")
        await env.start(force_build=False)
    assert luxor.kinds() == ["docker", "native"]
    assert "Luxor's own holds port 22 when" in caplog.text


async def test_docker_snapshot_from_the_environment_does_not_block_native(tmp_path, monkeypatch):
    monkeypatch.setenv("LUXOR_HARBOR_SNAPSHOT_ID", "snap-1")
    luxor = use(monkeypatch, Luxor())
    await native_env(tmp_path).start(force_build=False)
    assert luxor.kinds() == ["native"]
    assert "snapshot_id" not in luxor.created[0]


async def test_runtime_docker_never_boots_the_image(tmp_path, monkeypatch):
    luxor = use(monkeypatch, Luxor())
    await native_env(tmp_path, runtime="docker").start(force_build=False)
    assert luxor.kinds() == ["docker"]


async def test_forced_build_uses_the_dockerfile(tmp_path, monkeypatch):
    luxor = use(monkeypatch, Luxor())
    await native_env(tmp_path / "a", dockerfile="FROM x\n").start(force_build=True)
    await native_env(tmp_path / "b").start(force_build=True)
    assert luxor.kinds() == ["docker", "native"]
    with pytest.raises(ValueError, match="forced build"):
        await native_env(tmp_path / "c", dockerfile="FROM x\n", runtime="native").start(True)


def test_invalid_options_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="not one of auto, native, docker"):
        native_env(tmp_path / "a", runtime="podman")
    with pytest.raises(ValueError, match="'ghcr' is not a credential ID.*credential list"):
        native_env(tmp_path / "c", env_kwargs={"registry_credential": "ghcr"})
    with pytest.raises(ValueError, match="Unknown option 'runtme'. Did you mean 'runtime'"):
        native_env(tmp_path / "d", env_kwargs={"runtme": "native"})
    with pytest.raises(ValueError, match="Unknown option 'zzz'. Luxor's options are runtime, "):
        native_env(tmp_path / "e", env_kwargs={"zzz": 1})
    # Harbor's own arguments pass.
    native_env(tmp_path / "f", env_kwargs={"auto_mounting": False, "enable_ssh": False})
    with pytest.raises(ValueError, match="registry_credential needs"):
        native_env(tmp_path / "b", runtime="docker", env_kwargs={"registry_credential": CREDENTIAL})


async def test_native_vms_cannot_restrict_the_network_later(tmp_path):
    env = native_env(tmp_path / "native")
    assert not env.capabilities.dynamic_network_policy
    with pytest.raises(ValueError):
        await env.set_network_policy(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
    assert native_env(tmp_path / "docker", runtime="docker").capabilities.dynamic_network_policy


# ── Images Luxor hasn't prepared, or can't ───────────────────────────────


async def test_auto_uses_docker_while_the_image_is_prepared(tmp_path, monkeypatch, caplog):
    builds = Builds()
    luxor = use(monkeypatch, Luxor([not_ready()]), builds)
    with caplog.at_level("INFO"):
        await native_env(tmp_path).start(force_build=False)
    assert luxor.kinds() == ["native", "docker"]
    assert luxor.created[1]["metadata"]["harbor_runtime"] == "docker"
    assert builds.waits == []
    assert "running this trial in Docker" in caplog.text


@pytest.mark.parametrize(
    "kwargs",
    [{"runtime": "native"}, {"env_kwargs": {"registry_credential": CREDENTIAL}}],
)
async def test_native_waits_for_the_image(tmp_path, monkeypatch, kwargs):
    builds = Builds()
    luxor = use(monkeypatch, Luxor([not_ready("b1"), not_ready("b2")]), builds)
    kwargs.setdefault("env_kwargs", {})["base_url"] = "https://eu.example"
    await native_env(tmp_path, build_timeout_sec=600, **kwargs).start(force_build=False)
    assert luxor.kinds() == ["native"] * 3
    assert [build for build, _ in builds.waits] == ["b1", "b2"]
    assert all(0 < timeout <= 590 for _, timeout in builds.waits)
    assert builds.client_kwargs[0] == {"base_url": "https://eu.example"}
    credential = kwargs["env_kwargs"].get("registry_credential")
    assert luxor.created[0]["container_image"].credential == credential


async def test_native_wait_ends_before_harbors_start_timeout(tmp_path, monkeypatch):
    use(monkeypatch, Luxor([not_ready()]), Builds(TimeoutError("timeout")))
    env = native_env(tmp_path, runtime="native", build_timeout_sec=600)
    with pytest.raises(TimeoutError, match="still preparing acme/task:1.*=600"):
        await env.start(force_build=False)


FALLBACK_ERRORS = [
    ContainerImageTooLargeError("IMAGE_TOO_LARGE: over 10 GiB", "IMAGE_TOO_LARGE"),
    ContainerImagePullFailedError("IMAGE_PULL_FAILED: 429", "IMAGE_PULL_FAILED"),
    TemplateBuildFailedError("BUILD_CAPACITY_UNAVAILABLE"),
    QuotaExceededError("IMAGE_TEMPLATE_LIMIT_REACHED: 100 of 100"),
    QuotaExceededError("STORAGE_LIMIT_REACHED: full"),
    UnavailableError("registry outage"),
]


@pytest.mark.parametrize("error", FALLBACK_ERRORS, ids=lambda e: str(e).split(":")[0])
async def test_auto_falls_back_to_docker(tmp_path, monkeypatch, caplog, error):
    monkeypatch.setattr(luxor_env, "_reported_fallbacks", set())
    luxor = use(monkeypatch, Luxor([error]))
    await native_env(tmp_path / "auto").start(force_build=False)
    assert luxor.kinds() == ["native", "docker"]
    assert str(error) in caplog.text

    luxor = use(monkeypatch, Luxor([error]))
    reason = str(error).split(":")[0]
    with pytest.raises(SandboxBuildFailedError, match=f"(?s){reason}.*Pass --ek runtime=auto"):
        await native_env(tmp_path / "native", runtime="native").start(force_build=False)
    assert luxor.kinds() == ["native"]


async def test_a_workspace_limit_is_warned_about_once(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(luxor_env, "_reported_fallbacks", set())
    limit = "IMAGE_TEMPLATE_LIMIT_REACHED: 100 of 100"
    use(monkeypatch, Luxor([QuotaExceededError(limit), QuotaExceededError(limit)]))
    with caplog.at_level("INFO"):
        for name in ("a", "b"):
            await native_env(tmp_path / name).start(force_build=False)
    levels = [r.levelname for r in caplog.records if limit in r.message]
    assert levels == ["WARNING", "INFO"]


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (
            ContainerImagePullFailedError("IMAGE_NOT_FOUND: no x", "IMAGE_NOT_FOUND"),
            SandboxBuildFailedError,
        ),
        (QuotaExceededError("daily spending limit"), QuotaExceededError),
        (SandboxError("boom"), SandboxError),
    ],
)
async def test_errors_docker_would_hit_too_are_raised(tmp_path, monkeypatch, error, raised):
    luxor = use(monkeypatch, Luxor([error]))
    with pytest.raises(raised, match=str(error)):
        await native_env(tmp_path).start(force_build=False)
    assert luxor.kinds() == ["native"]


@pytest.mark.parametrize(
    ("code", "hint"),
    [
        ("IMAGE_REGISTRY_CREDENTIAL_MISSING", "add a login .* `luxor registry credential add`"),
        ("IMAGE_REGISTRY_AUTH_FAILED", "`luxor registry credential update`"),
        ("IMAGE_REGISTRY_CREDENTIAL_AMBIGUOUS", "several. Pass --ek registry_credential=ID"),
    ],
)
async def test_registry_errors_say_what_to_do(tmp_path, monkeypatch, code, hint):
    text = f"{code}: several; set container_image.credential_id"
    use(monkeypatch, Luxor([ContainerImagePullFailedError(text, code)]))
    with pytest.raises(SandboxBuildFailedError, match=hint):
        await native_env(tmp_path).start(force_build=False)


@pytest.mark.parametrize("runtime", ["auto", "docker"])
@pytest.mark.parametrize(
    "error",
    [
        CapacityUnavailableError("no capacity"),
        RateLimitedError("rate limited"),
        QuotaExceededError("concurrent vCPU limit reached"),
    ],
)
async def test_full_workspace_is_waited_out(tmp_path, monkeypatch, caplog, runtime, error):
    monkeypatch.setattr(luxor_env.random, "uniform", lambda *_: 0)
    luxor = use(monkeypatch, Luxor([error, error]))
    luxor.fail_docker = True
    with caplog.at_level("INFO"):
        await native_env(tmp_path / "a", runtime=runtime).start(force_build=False)
    assert len(luxor.created) == 3
    assert caplog.text.count("Waiting for room to start a Luxor VM") == 1

    # Harbor's start timeout is nearly over.
    luxor.errors = [error]
    env = native_env(tmp_path / "b", runtime=runtime, build_timeout_sec=5)
    with pytest.raises(type(error)):
        await env.start(force_build=False)


async def test_failed_docker_pull_waits_for_luxor_to_prepare_the_image(tmp_path, monkeypatch):
    def results(argv):
        denied = argv[:2] == ["docker", "pull"]
        return FakeResult(exit_code=1, stderr_text="denied") if denied else FakeResult()

    monkeypatch.setattr(FakeSandbox, "results", results)
    builds = Builds()
    luxor = use(monkeypatch, Luxor([not_ready(), not_ready()]), builds)
    env = native_env(tmp_path / "preparing")
    await env.start(force_build=False)
    assert luxor.kinds() == ["native", "docker", "native", "native"]
    assert luxor.sandboxes[0].closed
    assert env._sandbox is luxor.sandboxes[1]
    assert len(builds.waits) == 1

    # Still a pull error if Luxor can't boot the image after all.
    too_large = FALLBACK_ERRORS[0]
    use(monkeypatch, Luxor([not_ready(), too_large]))
    with pytest.raises(luxor_env.ImagePullError, match="denied"):
        await native_env(tmp_path / "unbootable").start(force_build=False)

    # And when Luxor isn't preparing it.
    luxor = use(monkeypatch, Luxor())
    with pytest.raises(luxor_env.ImagePullError, match="denied"):
        await native_env(tmp_path / "docker", runtime="docker").start(force_build=False)
    assert luxor.kinds() == ["docker"]


@pytest.mark.parametrize(
    "vm",
    [
        type("NoTar", (NativeVM,), {"tar": ""}),
        type("NeverReady", (NativeVM,), {"ready_error": TimeoutError("not ready")}),
        type("Died", (NativeVM,), {"ready_error": SandboxError("entered TERMINATED")}),
    ],
    ids=lambda vm: vm.__name__,
)
async def test_vm_that_cannot_run_the_task_is_replaced(tmp_path, monkeypatch, vm):
    luxor = use(monkeypatch, Luxor(vm=vm))
    env = native_env(tmp_path / "auto")
    await env.start(force_build=False)
    assert luxor.kinds() == ["native", "docker"]
    assert luxor.sandboxes[0].closed
    assert env._sandbox is luxor.sandboxes[1]
    assert env._native is None

    luxor = use(monkeypatch, Luxor(vm=vm))
    env = native_env(tmp_path / "native", runtime="native")
    with pytest.raises(Exception, match="no tar|not ready|TERMINATED"):
        await env.start(force_build=False)
    assert luxor.sandboxes[0].closed


@pytest.mark.parametrize(
    ("runtime", "build_timeout_sec", "expected"),
    [("auto", 600, 90), ("native", 600, 300), ("auto", 40, 30), ("native", 40, 30), ("auto", 5, 1)],
)
async def test_ready_wait_stays_within_harbors_start_timeout(
    tmp_path, monkeypatch, runtime, build_timeout_sec, expected
):
    luxor = use(monkeypatch, Luxor())
    env = native_env(tmp_path, runtime=runtime, build_timeout_sec=build_timeout_sec)
    await env.start(force_build=False)
    assert luxor.sandboxes[0].ready_timeout == pytest.approx(expected, abs=1)


async def test_cancelled_native_start_keeps_the_vm_for_cleanup(tmp_path, monkeypatch):
    class Slow(NativeVM):
        async def wait_ready(self, timeout):
            await asyncio.sleep(60)

    luxor = use(monkeypatch, Luxor(vm=Slow))
    env = native_env(tmp_path)
    task = asyncio.create_task(env.start(force_build=False))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert luxor.sandboxes[0].closed
    await env.stop(delete=True)


# ── Session cleanup ─────────────────────────────────────────────────────


@pytest.mark.parametrize("error", [TimeoutError(), CommandTimeoutError("deadline exceeded")])
async def test_auto_waits_for_termination_before_falling_back(tmp_path, monkeypatch, error):
    vm = NativeVM()
    vm.ready_error = TimeoutError("not ready")
    vm.close_if_open = AsyncMock(side_effect=[error, InvalidStateError("already terminating")])
    vm.refresh = AsyncMock(return_value=SimpleNamespace(state="TERMINATING"))
    luxor = use(monkeypatch, Luxor(vm=lambda: vm))
    env = native_env(tmp_path)
    await env.start(force_build=False)
    assert luxor.kinds() == ["native", "docker"]
    assert vm.close_if_open.await_count == 2
    vm.refresh.assert_awaited_once()
    await env.stop(delete=True)
    assert luxor.sandboxes[1].closed


async def test_failed_termination_blocks_fallback_and_stop_can_retry(tmp_path, monkeypatch, caplog):
    vm = NativeVM()
    vm.ready_error = TimeoutError("not ready")
    vm.close_if_open = AsyncMock(side_effect=CommandTimeoutError("deadline exceeded"))
    luxor = use(monkeypatch, Luxor(vm=lambda: vm))
    env = native_env(tmp_path)
    with pytest.raises(luxor_env.SandboxTerminationError, match="deadline exceeded"):
        await env.start(force_build=False)
    assert luxor.kinds() == ["native"]
    assert env._sandbox is vm
    assert vm.close_if_open.await_count == luxor_env.CLOSE_ATTEMPTS

    vm.close_if_open.side_effect = InvalidStateError("busy")
    vm.refresh = AsyncMock(return_value=SimpleNamespace(state="RUNNING"))
    caplog.clear()
    await env.stop(delete=True)
    assert f"luxor sandbox terminate {vm.id}" in caplog.text
    assert env._sandbox is vm

    vm.close_if_open.reset_mock(side_effect=True)
    await env.stop(delete=True)
    await env.stop(delete=True)
    vm.close_if_open.assert_awaited_once()
    assert env._sandbox is None


@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_create_keeps_the_admitted_vm_even_on_cancellation(
    tmp_path, monkeypatch, cancel
):
    vm = FakeSandbox()
    admitted = asyncio.Event()
    finish = asyncio.Event()

    async def create(**kwargs):
        admitted.set()
        await finish.wait()
        raise WaitReadyFailedError("not ready", vm)

    monkeypatch.setattr(FakeSandbox, "create", create)
    env = make_env(tmp_path)
    task = asyncio.create_task(env.start(force_build=False))
    await admitted.wait()
    if cancel:
        task.cancel()
    finish.set()
    with pytest.raises(asyncio.CancelledError if cancel else WaitReadyFailedError):
        await task
    assert vm.closed
    assert env._sandbox is None


@pytest.mark.parametrize("with_info", [True, False])
async def test_failed_template_create_only_returns_session_info(tmp_path, monkeypatch, with_info):
    vm = SimpleNamespace(id="sess-2", close=AsyncMock())
    info = SimpleNamespace(id=vm.id) if with_info else None
    builds = Builds()
    builds.get = AsyncMock(return_value=vm)
    use(monkeypatch, Luxor([TemplateRuntimeFailedError("failed", info)]), builds)
    env = native_env(tmp_path, env_kwargs={"base_url": "https://eu.example"})
    with pytest.raises(TemplateRuntimeFailedError):
        await env.start(force_build=False)
    if with_info:
        builds.get.assert_awaited_once_with(vm.id)
        assert builds.client_kwargs == [{"base_url": "https://eu.example"}]
        vm.close.assert_awaited_once()
    else:
        builds.get.assert_not_awaited()


async def test_stop_retries_lookup_after_failed_template_create(tmp_path, monkeypatch, caplog):
    info = SimpleNamespace(id="sess-3")
    vm = SimpleNamespace(close=AsyncMock())
    builds = Builds()
    builds.get = AsyncMock(side_effect=[SandboxError("failed lookup"), vm])
    use(monkeypatch, Luxor([TemplateRuntimeFailedError("template failed", info)]), builds)
    env = native_env(tmp_path)
    with pytest.raises(TemplateRuntimeFailedError):
        await env.start(force_build=False)
    assert "luxor sandbox terminate sess-3" in caplog.text
    await env.stop(delete=True)
    await env.stop(delete=True)
    vm.close.assert_awaited_once()


class Listing(Builds):
    """Stands in for AsyncClient's list and get, showing *vm* from the *shows_up*th list on."""

    def __init__(self, vm=None, shows_up=1, errors=()):
        super().__init__()
        self.vm, self.shows_up, self.errors = vm, shows_up, list(errors)
        self.listed: list[list[str]] = []

    async def list(self, *, tags):
        self.listed.append(tags)
        if self.errors and (error := self.errors.pop(0)):
            raise error
        return [self.vm] if self.vm and len(self.listed) >= self.shows_up else []

    async def get(self, sandbox_id):
        assert sandbox_id == self.vm.id
        return self.vm


@pytest.mark.parametrize("shows_up", [1, 2])
@pytest.mark.parametrize("error", [CommandTimeoutError("deadline"), UnavailableError("reset")])
async def test_create_with_a_lost_answer_finds_and_terminates_the_vm(
    tmp_path, monkeypatch, error, shows_up
):
    vm = SimpleNamespace(id="sess-4", close=AsyncMock())
    listing = Listing(vm, shows_up)
    luxor = use(monkeypatch, Luxor([error]), listing)
    env = native_env(tmp_path, runtime="native")
    with pytest.raises(Exception, match=str(error)):
        await env.start(force_build=False)
    vm.close.assert_awaited_once()
    assert env._session.id is None
    shared, own = luxor.created[0]["tags"]
    assert shared == "harbor"
    assert len(own) <= 32
    assert listing.listed == [[own]] * shows_up


async def test_auto_terminates_the_vm_of_a_lost_answer_before_docker(tmp_path, monkeypatch):
    vm = SimpleNamespace(id="sess-5", close=AsyncMock())
    listing = Listing(vm, errors=[UnavailableError("list failed")])
    luxor = use(monkeypatch, Luxor([UnavailableError("reset")]), listing)
    await native_env(tmp_path).start(force_build=False)
    vm.close.assert_awaited_once()
    assert luxor.kinds() == ["native", "docker"]


@pytest.mark.parametrize("errors", [["x", "x", "x"], [None, None, "x"]])
async def test_auto_does_not_use_docker_when_a_create_may_have_worked(
    tmp_path, monkeypatch, errors
):
    listing = Listing(errors=[error and UnavailableError(error) for error in errors])
    luxor = use(monkeypatch, Luxor([UnavailableError("reset")]), listing)
    with pytest.raises(luxor_env.CreateOutcomeUnknownError) as failure:
        await native_env(tmp_path).start(force_build=False)
    assert luxor.kinds() == ["native"]
    assert f"sandbox tagged {luxor.created[0]['tags'][1]}" in str(failure.value)


async def test_create_that_hangs_is_looked_up_by_its_own_tag(tmp_path, monkeypatch):
    class Hangs(Luxor):
        async def create(self, **kwargs):
            self.created.append(kwargs)
            await asyncio.sleep(60)

    monkeypatch.setattr(luxor_env, "CREATE_TIMEOUT_SEC", 0.01)
    monkeypatch.setattr(luxor_env, "FIND_TIMEOUT_SEC", 0.05)
    luxor = use(monkeypatch, Hangs(), Listing())
    env = native_env(tmp_path)
    with pytest.raises(TimeoutError) as failure:
        await env.start(force_build=False)
    message = str(failure.value)
    assert "timed out" in message and f"tagged {luxor.created[0]['tags'][1]}" in message


async def test_second_cancellation_does_not_interrupt_cleanup(tmp_path, monkeypatch):
    closing, finish = asyncio.Event(), asyncio.Event()

    class Slow(NativeVM):
        async def wait_ready(self, timeout):
            await asyncio.sleep(60)

        async def close_if_open(self):
            closing.set()
            await finish.wait()
            await super().close_if_open()

    luxor = use(monkeypatch, Luxor(vm=Slow))
    env = native_env(tmp_path)
    task = asyncio.create_task(env.start(force_build=False))
    await asyncio.sleep(0.05)
    task.cancel()
    await closing.wait()
    task.cancel()
    await asyncio.sleep(0)
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert luxor.sandboxes[0].closed


async def test_prepare_cleans_up_an_admitted_session(monkeypatch):
    vm = FakeSandbox()
    monkeypatch.setattr(
        FakeSandbox, "create", AsyncMock(side_effect=WaitReadyFailedError("not ready", vm))
    )
    assert await cli._prepare("test") == 1
    assert vm.closed


# ── Dockerfile tasks ─────────────────────────────────────────────────────


class Templates(Builds):
    """Stands in for AsyncClient's templates; builds end in *outcomes*, then READY."""

    def __init__(self, *outcomes: str):
        super().__init__()
        self.outcomes = list(outcomes)
        self.existing: dict[str, SimpleNamespace] = {}
        self.create_error: Exception | None = None
        self.create_errors: list[Exception] = []
        self.build_errors: list[Exception] = []
        self.hidden_for = 0  # How many list calls miss the templates.
        self.creates = 0
        self.builds = 0
        self.deleted: list[str] = []

    async def create(self, *, name, spec, tags):
        assert tags == ["harbor"]
        self.creates += 1
        await asyncio.sleep(0)
        if self.create_errors:
            raise self.create_errors.pop(0)
        if self.create_error:
            raise self.create_error
        if name in self.existing:
            raise TemplateExistsError("exists")
        self.existing[name] = SimpleNamespace(id=name, name=name, spec=spec, latest_build=None)
        return self.existing[name]

    async def list(self, *, tags):
        if self.hidden_for:
            self.hidden_for -= 1
            return []
        return list(self.existing.values())

    async def delete(self, template_id):
        self.deleted.append(template_id)

    async def build(self, template):
        if self.build_errors:
            raise self.build_errors.pop(0)
        self.builds += 1
        template.latest_build = SimpleNamespace(
            id=f"build-{self.builds}", state="BUILDING", error=None, events=()
        )
        return template.latest_build

    async def wait_build(self, build_id, *, timeout):
        self.finish()
        self.waits.append((build_id, timeout))
        [template] = self.existing.values()
        if template.latest_build.state == "FAILED":
            log = SimpleNamespace(type="log", data="E: Unable to locate package nope\n")
            build = SimpleNamespace(events=(log,))
            raise TemplateBuildFailedError("Line 2: RUN failed", build)

    def finish(self):
        for template in self.existing.values():
            state = self.outcomes.pop(0) if self.outcomes else "READY"
            template.latest_build.state = state
            template.latest_build.error = "Line 2: RUN failed" if state == "FAILED" else None


class TemplateLuxor(Luxor):
    """Only boots a template that has a READY build."""

    def __init__(self, templates: Templates):
        super().__init__()
        self.templates = templates

    async def create(self, **kwargs):
        if name := kwargs.get("image"):
            template = self.templates.existing.get(name)
            if not template or not template.latest_build or template.latest_build.state != "READY":
                raise RegistryImageNotFoundError("registry image not found")
        return await super().create(**kwargs)


@pytest.fixture
def templates(monkeypatch):
    def make(*outcomes):
        monkeypatch.setattr(dockerfile, "_attempted", set())
        monkeypatch.setattr(luxor_env, "_reported_fallbacks", set())
        templates = Templates(*outcomes)
        return templates, use(monkeypatch, TemplateLuxor(templates), templates)

    return make


def dockerfile_env(tmp_path, runtime="auto", text='FROM x\nCMD ["serve"]\n', **kwargs):
    return native_env(tmp_path, runtime=runtime, docker_image=None, dockerfile=text, **kwargs)


async def test_dockerfile_is_built_once_and_then_booted(tmp_path, templates):
    built, luxor = templates()
    await dockerfile_env(tmp_path / "a").start(force_build=False)
    await dockerfile_env(tmp_path / "b").start(force_build=False)
    assert luxor.kinds() == ["docker", "docker"]
    assert built.builds == 1

    built.finish()
    env = dockerfile_env(tmp_path / "c")
    await env.start(force_build=False)
    assert env._native is not None
    assert luxor.kinds()[-1] == "native"
    [name] = built.existing
    assert luxor.created[-1]["image"] == name
    assert "CMD" not in str(built.existing[name].spec)


async def test_simultaneous_trials_upload_and_build_once(tmp_path, templates):
    built, luxor = templates()
    envs = [dockerfile_env(tmp_path / str(i)) for i in range(4)]
    await asyncio.gather(*(env.start(force_build=False) for env in envs))
    assert (built.creates, built.builds) == (1, 1)
    assert luxor.kinds() == ["docker"] * 4


@pytest.fixture
def waits(monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(dockerfile, "asyncio", SimpleNamespace(**vars(asyncio) | {"sleep": sleep}))
    return waits


async def test_upload_racing_with_another_process_is_retried(tmp_path, templates, waits):
    built, _ = templates()
    changed = "the build context changed during the upload; retry"
    built.create_errors = [SandboxError(changed), SandboxError(changed)]
    await dockerfile_env(tmp_path / "a", "native").start(force_build=False)
    assert waits == [1, 2]
    assert (built.creates, built.builds) == (3, 1)

    built.existing.clear()
    built.create_errors = [SandboxError(changed)] * 5
    with pytest.raises(SandboxBuildFailedError, match="changed during"):
        await dockerfile_env(tmp_path / "b", "native").start(force_build=False)


async def test_template_that_is_not_visible_yet_is_waited_for(tmp_path, templates, waits):
    built, luxor = templates()
    built.build_errors = [TemplateNotFoundError("template not found")] * 2
    await dockerfile_env(tmp_path / "a", "native").start(force_build=False)
    assert waits == [1, 2]

    # Another process created it: the first lookup and the one after the conflict miss it.
    [template] = built.existing.values()
    template.latest_build.state = "BUILDING"
    built.hidden_for = 2
    await dockerfile_env(tmp_path / "b", "native").start(force_build=False)
    assert waits == [1, 2, 1]
    assert (built.builds, luxor.kinds()) == (1, ["native"] * 2)

    built.existing.clear()
    built.build_errors = [TemplateNotFoundError("template not found")] * 5
    with pytest.raises(SandboxBuildFailedError, match="template not found"):
        await dockerfile_env(tmp_path / "c", "native").start(force_build=False)


async def test_template_created_by_another_process_is_followed(tmp_path, templates):
    built, luxor = templates()
    create = built.create

    async def loses_the_race(**kwargs):
        await built.build(await create(**kwargs))
        raise TemplateExistsError("exists")

    built.create = loses_the_race
    await dockerfile_env(tmp_path, "native").start(force_build=False)
    assert (built.builds, luxor.kinds()) == (1, ["native"])


async def test_native_waits_for_the_dockerfile_build(tmp_path, templates):
    built, luxor = templates()
    await dockerfile_env(tmp_path, "native").start(force_build=False)
    assert luxor.kinds() == ["native"]
    assert [build for build, _ in built.waits] == ["build-1"]


async def test_failed_dockerfile_build(tmp_path, templates):
    built, luxor = templates("FAILED", "FAILED")
    with pytest.raises(SandboxBuildFailedError, match="(?s)RUN failed.*Unable to locate.*=auto"):
        await dockerfile_env(tmp_path / "a", "native").start(force_build=False)
    # Not built again by the same job.
    with pytest.raises(SandboxBuildFailedError, match="RUN failed"):
        await dockerfile_env(tmp_path / "b", "native").start(force_build=False)
    assert built.builds == 1
    await dockerfile_env(tmp_path / "c").start(force_build=False)
    assert luxor.kinds() == ["docker"]

    # A later job tries once more, in case the cause was temporary.
    dockerfile._attempted.clear()
    built.outcomes = ["READY"]
    await dockerfile_env(tmp_path / "d", "native").start(force_build=False)
    assert built.builds == 2
    assert luxor.kinds() == ["docker", "native"]


async def test_dockerfile_build_that_just_finished_is_booted(tmp_path, templates):
    built, luxor = templates()
    await dockerfile_env(tmp_path / "a").start(force_build=False)
    create = luxor.create

    async def finishes_after_the_first_try(**kwargs):
        try:
            return await create(**kwargs)
        except RegistryImageNotFoundError:
            built.finish()
            raise

    luxor.create = finishes_after_the_first_try
    await dockerfile_env(tmp_path / "b").start(force_build=False)
    assert luxor.kinds() == ["docker", "native"]


@pytest.mark.parametrize(
    ("text", "error", "reason"),
    [
        ("FROM x\nENTRYPOINT serve\n", None, "sets an ENTRYPOINT"),
        ("FROM x\nRUN <<E\ntrue\nE\nCMD a\n", None, "CMD and a heredoc"),
        ("# escape=`\nFROM x\nCMD a\n", None, "escape directive"),
        ("FROM x AS b\nFROM y\n", ValueError("Dockerfile line 2: second FROM"), "second FROM"),
        ("FROM x\n", QuotaExceededError("IMAGE_TEMPLATE_LIMIT_REACHED: 100"), "LIMIT_REACHED"),
        ("FROM x\n", SandboxError("permission denied"), "starting its build failed: permission"),
    ],
)
async def test_dockerfiles_luxor_cannot_build_run_in_docker(
    tmp_path, templates, caplog, text, error, reason
):
    built, luxor = templates()
    built.create_error = error
    await dockerfile_env(tmp_path / "a", text=text).start(force_build=False)
    assert luxor.kinds() == ["docker"]
    assert reason in caplog.text
    with pytest.raises(SandboxBuildFailedError, match=reason):
        await dockerfile_env(tmp_path / "b", "native", text=text).start(force_build=False)


async def test_template_name_taken_by_something_else(tmp_path, templates, waits):
    built, luxor = templates()
    built.create_error = TemplateExistsError("exists")
    await dockerfile_env(tmp_path).start(force_build=False)
    assert luxor.kinds() == ["docker"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("FROM x\nRUN a\n", "FROM x\nRUN a\n"),
        ('FROM x\nCMD ["a"]\nRUN b\n', "FROM x\nRUN b\n"),
        ("FROM x\n  cmd a \\\n  b\nRUN c", "FROM x\nRUN c"),
        ("FROM x\nCMD a", "FROM x\n"),
        ("FROM x\nCMD a \\\n# note\n\n  b\nRUN c\n", "FROM x\nRUN c\n"),
        # Lines of other instructions that start with the same word.
        ("FROM x\nRUN env \\\n  cmd --a\nCMD z\n", "FROM x\nRUN env \\\n  cmd --a\n"),
        ("FROM x\nRUN a \\\n  # note\n  CMD b\n", "FROM x\nRUN a \\\n  # note\n  CMD b\n"),
        ("FROM x\nRUN a \\\n  entrypoint b\n", "FROM x\nRUN a \\\n  entrypoint b\n"),
        ("# CMD a\nFROM x\n", "# CMD a\nFROM x\n"),
        # As BuildKit reads them: only a single trailing backslash continues the line.
        ("FROM x\nRUN a\\\\\nCMD b\n", "FROM x\nRUN a\\\\\n"),
        ("FROM x\nRUN a\\\\\\\nCMD b\n", "FROM x\nRUN a\\\\\\\n"),
        ("FROM x\nRUN a \\ \n\\\nCMD b\n", "FROM x\nRUN a \\ \n\\\nCMD b\n"),
        ("FROM x\nENV CMD=a\nRUN echo CMD\n", "FROM x\nENV CMD=a\nRUN echo CMD\n"),
        ("FROM x\nRUN cat <<E\nhi\nE\n", "FROM x\nRUN cat <<E\nhi\nE\n"),
    ],
)
def test_template_dockerfile_drops_cmd(text, expected):
    assert template_dockerfile(text) == expected


def test_template_name_follows_content_and_size(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "Dockerfile").write_text("FROM x\n")
    a, b = tmp_path / "a", tmp_path / "b"
    name = template_name("Org/My Task", a, (1, 2048, 20))
    assert name.startswith("harbor-org-my-task-")
    assert name == template_name("Org/My Task", b, (1, 2048, 20))
    assert name != template_name("Org/My Task", a, (2, 2048, 20))
    (b / "data.txt").write_text("x")
    assert name != template_name("Org/My Task", b, (1, 2048, 20))


async def test_cleanup_images_only_deletes_dockerfile_images(monkeypatch, capsys):
    built = Templates()
    for name in ("harbor-task-1", "someone-elses"):
        built.existing[name] = SimpleNamespace(id=name, name=name)
    monkeypatch.setattr(cli, "AsyncClient", built)
    assert await cli._cleanup_images() == 0
    assert built.deleted == ["harbor-task-1"]
    assert "deleted 1 of 1" in capsys.readouterr().out


# ── Working directory and entrypoint ─────────────────────────────────────


@pytest.mark.parametrize(
    ("runtime", "workdir"),
    [({"working_dir": "/app"}, "/app"), ({}, "/"), (None, "/root")],
)
async def test_commands_run_in_the_images_workdir(tmp_path, monkeypatch, runtime, workdir):
    vm = type("VM", (NativeVM,), {"runtime": runtime})
    env, sandbox = await booted(tmp_path, monkeypatch, vm)
    await env.exec("a")
    await env.exec("b", cwd="/tmp")
    assert [c["argv"][4] for c in sandbox.commands()][-2:] == [workdir, "/tmp"]
    # /root would keep other users from starting at all.
    assert {c["cwd"] for c in sandbox.commands()} == {"/"}


async def test_task_workdir_wins_and_is_created(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch, workdir="/task")
    await env.exec("a")
    assert [(c["argv"][4], c["argv"][6]) for c in sandbox.commands()] == [
        ("/", "mkdir -p /task"),
        ("/task", "a"),
    ]


async def test_entrypoint_runs_like_docker_run(tmp_path, monkeypatch):
    vm = type("VM", (NativeVM,), {"runtime": {"entrypoint": ["tini", "--"], "cmd": ["serve"]}})
    _, sandbox = await booted(tmp_path, monkeypatch, vm, persistent_env={"A": "1"})
    [call] = [c for c in sandbox.calls if c["argv"][2] == ENTRYPOINT_SCRIPT]
    assert call["argv"][3:] == ["harbor", "/", "tini", "--", "sh", "-c", "sleep infinity"]
    assert (call["env"], call["privileged"], call["user"]) == ({"A": "1"}, False, None)


# ── Exec ─────────────────────────────────────────────────────────────────


async def test_exec_passes_env_user_and_timeout(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch, persistent_env={"A": "1"})
    await env.exec("echo hi", env={"B": "2"}, user="agent", timeout_sec=5)
    call = sandbox.commands()[-1]
    assert call["argv"][6] == "echo hi"
    assert (call["env"], call["user"], call["privileged"]) == ({"A": "1", "B": "2"}, "agent", False)

    sandbox.outcomes = [FakeResult(timed_out=True, exit_code=-1)]
    with pytest.raises(RuntimeError, match="timed out after 5 seconds"):
        await env.exec("sleep 9", timeout_sec=5)


async def test_exec_users(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    for user in (None, "root", 0, "agent", 1000, 4242, 4242):
        await env.exec("id", user=user)
    users = [c["user"] for c in sandbox.commands()][-7:]
    assert users == [None, "root", "root", "agent", "agent", "harbor-4242-0", "harbor-4242-0"]
    added = [c["argv"][2] for c in sandbox.calls if ">>/etc/passwd" in c["argv"][2]]
    assert added == [
        f"printf %s {shlex.quote('harbor-4242-0:x:4242:0::/:/bin/sh' + chr(10))} >>/etc/passwd"
    ]

    result = await env.exec("id", user="ghost")
    assert result.return_code == 1
    assert "unable to find user ghost" in result.stderr


async def test_killed_command_reports_sigkill(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    sandbox.outcomes = [FakeResult(exit_code=-1)]
    assert (await env.exec("pkill -9 -f x")).return_code == 137


async def test_guest_agent_restart_reads_as_a_killed_command(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    lost = SandboxError("stream closed before exit")

    sandbox.outcomes = [lost]
    sandbox.guest_pid = "1200"
    result = await env.exec("kill -9 -1")
    assert (result.return_code, "every process" in result.stderr) == (137, True)

    # The same agent still runs: the connection dropped, so the outcome is unknown.
    sandbox.outcomes = [lost]
    with pytest.raises(SandboxError, match="stream closed"):
        await env.exec("make")


async def test_lost_session_raises_the_original_error(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    sandbox.outcomes = [SandboxError("stream closed before exit")]
    monkeypatch.setattr(
        env._native, "_shell", lambda *a, **k: (_ for _ in ()).throw(SessionTerminatedError("gone"))
    )
    with pytest.raises(SandboxError, match="stream closed"):
        await env.exec("make")

    monkeypatch.setattr("luxor_harbor.native.GUEST_RESTART_TIMEOUT_SEC", 0)
    sandbox.outcomes = [SandboxError("stream closed before exit")]
    monkeypatch.setattr(
        env._native, "_shell", lambda *a, **k: (_ for _ in ()).throw(UnavailableError("down"))
    )
    with pytest.raises(SandboxError, match="stream closed"):
        await env.exec("make")


# ── Accounts ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("user", "account"),
    [
        ("agent", GuestAccount("agent")),
        ("1000", GuestAccount("agent")),
        ("agent:agent", GuestAccount("agent")),
        ("1000:1001", GuestAccount("agent")),
        (
            "agent:staff",
            GuestAccount("harbor-1000-50", "harbor-1000-50:x:1000:50::/home/agent:/bin/sh\n"),
        ),
        ("7", GuestAccount("harbor-7-0", "harbor-7-0:x:7:0::/:/bin/sh\n")),
        ("7:9", GuestAccount("harbor-7-9", "harbor-7-9:x:7:9::/:/bin/sh\n")),
    ],
)
def test_resolve_account(user, account):
    assert resolve_account(user, PASSWD, GROUP) == account


def test_resolve_account_edge_cases():
    added = resolve_account("7", PASSWD, GROUP)
    assert resolve_account("7", PASSWD + added.passwd_entry, GROUP) == GuestAccount("harbor-7-0")
    # Names Luxor's exec doesn't accept go through an alias.
    assert resolve_account("1x", "1x:x:5:6::/h:/bin/sh\n", "").name == "harbor-5-6"
    assert resolve_account("7", PASSWD.rstrip("\n"), GROUP).passwd_entry.startswith("\n")
    assert resolve_account("7", "", "").passwd_entry == "harbor-7-0:x:7:0::/:/bin/sh\n"
    # Digits of other scripts aren't ids, and must not reach /etc/passwd.
    for user, missing in (
        ("ghost", "user ghost"),
        ("agent:ghosts", "group ghosts"),
        ("\u0661\u0660", "user \u0661"),
        ("7:\u0661\u0660", "group \u0661"),
    ):
        with pytest.raises(UnknownUserError, match=f"unable to find {missing}"):
            resolve_account(user, PASSWD, GROUP)


# ── Files ────────────────────────────────────────────────────────────────


async def test_upload_file_replaces_the_target_as_root(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    local = tmp_path / "run.sh"
    local.write_text("x")
    local.chmod(0o755)
    await env.upload_file(local, "/opt/a dir/run.sh")
    [staged] = sandbox.fs.files
    call = sandbox.calls[-1]
    assert staged.startswith("/tmp/.harbor-")
    assert sandbox.fs.users == ["root"]
    assert "t='/opt/a dir/run.sh'" in call["argv"][2]
    assert "mkdir -p '/opt/a dir'" in call["argv"][2]
    assert 'chmod 755 "$t"' in call["argv"][2]
    assert call["privileged"]


async def test_upload_dir_unpacks_a_tar(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    source = tmp_path / "src"
    source.mkdir()
    (source / "a.txt").write_text("a")
    await env.upload_dir(source, "/tests")
    [staged] = sandbox.fs.files
    assert f"mkdir -p /tests && tar -xof {staged} -C /tests" in sandbox.calls[-1]["argv"][2]


async def test_failed_transfer_raises(tmp_path, monkeypatch):
    env, _ = await booted(tmp_path, monkeypatch)

    async def full(argv, **kwargs):
        return ExecResult(stderr="No space left on device", return_code=2)

    monkeypatch.setattr(env._native, "_run", full)
    with pytest.raises(RuntimeError, match="No space left"):
        await env.upload_dir(tmp_path, "/tests")
    with pytest.raises(RuntimeError, match="Packing /logs in the VM failed: No space left"):
        await env.download_dir("/logs", tmp_path / "out")


async def test_download_file_leaves_nothing_behind_on_failure(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    sandbox.fs.files["/logs/a"] = b"data"
    await env.download_file("/logs/a", tmp_path / "out" / "a")
    assert (tmp_path / "out" / "a").read_bytes() == b"data"
    with pytest.raises(SandboxError):
        await env.download_file("/logs/missing", tmp_path / "out" / "b")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["a"]


async def test_failed_upload_removes_the_staged_file(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    (tmp_path / "f").write_text("x")

    async def drops(path, chunks, *, mode, user):
        raise SandboxError("connection lost")

    monkeypatch.setattr(sandbox.fs, "write_stream", drops)
    for upload in (env.upload_file(tmp_path / "f", "/f"), env.upload_dir(tmp_path, "/d")):
        with pytest.raises(SandboxError, match="connection lost"):
            await upload
        assert sandbox.calls[-1]["argv"][2].startswith("rm -f /tmp/.harbor-")


async def test_cancelled_upload_removes_the_staged_file(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    (tmp_path / "f").write_text("x")

    async def stalls(*args, **kwargs):
        await asyncio.sleep(60)

    monkeypatch.setattr(sandbox.fs, "write_stream", stalls)
    task = asyncio.create_task(env.upload_file(tmp_path / "f", "/f"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sandbox.calls[-1]["argv"][2].startswith("rm -f /tmp/.harbor-")

    # A VM that no longer answers doesn't hold the cancellation up.
    monkeypatch.setattr("luxor_harbor.native.CLEANUP_TIMEOUT_SEC", 0.05)
    monkeypatch.setattr(env._native, "_run", stalls)
    task = asyncio.create_task(env.upload_file(tmp_path / "f", "/f"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)


async def test_failed_cleanup_does_not_hide_the_error(tmp_path, monkeypatch):
    env, _ = await booted(tmp_path, monkeypatch)

    async def gone(argv, **kwargs):
        if argv[2].startswith("rm -f "):
            raise SandboxError("VM is gone")
        return ExecResult(stderr="tar: /logs: Cannot open", return_code=2)

    monkeypatch.setattr(env._native, "_run", gone)
    with pytest.raises(RuntimeError, match="Packing /logs in the VM failed.*Cannot open"):
        await env.download_dir("/logs", tmp_path / "out")


async def test_stalled_transfers_time_out(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    (tmp_path / "f").write_text("x")
    env._native._transfer_timeout_sec = 0.05

    async def stalls(*args, **kwargs):
        await asyncio.sleep(60)

    async def stalls_reading(*args, **kwargs):
        await asyncio.sleep(60)
        yield b""

    monkeypatch.setattr(sandbox.fs, "write_stream", stalls)
    monkeypatch.setattr(sandbox.fs, "read_stream", stalls_reading)
    with pytest.raises(RuntimeError, match="File transfer timed out after 0.05 seconds"):
        await env.upload_file(tmp_path / "f", "/f")
    with pytest.raises(RuntimeError, match="File transfer timed out"):
        await env.download_file("/f", tmp_path / "out" / "g")
    assert list((tmp_path / "out").iterdir()) == []


async def test_download_dir_unpacks_and_cleans_up(tmp_path, monkeypatch):
    env, sandbox = await booted(tmp_path, monkeypatch)
    run = env._native._run
    source = tmp_path / "src"
    source.mkdir()
    (source / "a.txt").write_text("a")

    async def pack(argv, **kwargs):
        if argv[2].startswith("tar -cf "):
            archive = tmp_path / "x.tar"
            with tarfile.open(archive, "w") as tar:
                tar.add(source, arcname=".")
            sandbox.fs.files[argv[2].split()[2]] = archive.read_bytes()
            changed = "tar: ./a.txt: file changed as we read it\n"
            return ExecResult(stderr=changed, return_code=1)
        return await run(argv, **kwargs)

    monkeypatch.setattr(env._native, "_run", pack)
    await env.download_dir("/logs", tmp_path / "out")
    assert (tmp_path / "out" / "a.txt").read_text() == "a"
    assert sandbox.calls[-1]["argv"][2].startswith("rm -f /tmp/.harbor-")


@pytest.mark.parametrize(
    ("code", "stderr", "packed"),
    [
        (0, "", True),
        (1, "tar: ./a: file changed as we read it\n", True),
        (1, "tar: ./a: File removed before we read it\n", True),
        (1, "tar: ./a: file changed as we read it\ntar: ./b: Cannot open\n", False),
        (1, "", False),
        (2, "tar: ./a: file changed as we read it\n", False),
    ],
)
def test_packed(code, stderr, packed):
    assert _packed(ExecResult(return_code=code, stderr=stderr)) is packed


# ── The exec script, in a real shell ─────────────────────────────────────


def run_script(command: str, cwd: str = "/") -> tuple[subprocess.CompletedProcess, float]:
    started = time.monotonic()
    result = subprocess.run(
        ["sh", "-c", EXEC_SCRIPT, "harbor", cwd, uuid4().hex, command],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
        timeout=60,
    )
    return result, time.monotonic() - started


@pytest.mark.parametrize(
    ("command", "code", "stdout", "stderr"),
    [
        ("echo a; echo b >&2; exit 3", 3, "a\n", "b\n"),
        ("echo a >/dev/stderr; echo b >/dev/stderr", 0, "", "a\nb\n"),
        ("pwd; cat", 0, "/\n", ""),
    ],
)
def test_exec_script_relays_output_and_exit_code(command, code, stdout, stderr):
    result, _ = run_script(command)
    assert (result.returncode, result.stdout, result.stderr) == (code, stdout, stderr)


def test_exec_script_relays_all_of_a_large_output():
    result, _ = run_script("head -c 3000000 /dev/zero | tr '\\0' x")
    assert result.stdout == "x" * 3_000_000


def test_exec_script_reports_signals_and_missing_directories():
    assert run_script("kill -9 $$")[0].returncode == 137
    assert run_script("kill -TERM $$")[0].returncode == 143
    result, _ = run_script("true", cwd="/no/such/dir")
    assert result.returncode == 127
    assert "/no/such/dir" in result.stderr


def test_exec_script_does_not_wait_for_background_processes(tmp_path):
    ticks = tmp_path / "ticks"
    command = f"(for i in 1 2 3 4 5 6; do echo $i; echo $i >>{ticks}; sleep 0.5; done) & echo hi"
    result, elapsed = run_script(command)
    assert result.returncode == 0
    assert "hi" in result.stdout
    assert elapsed < 2.8
    # It keeps running, and writing to the output it inherited, after the call returned.
    deadline = time.monotonic() + 20
    while ticks.read_text().split() != ["1", "2", "3", "4", "5", "6"]:
        assert time.monotonic() < deadline
        time.sleep(0.1)


# ── Attach ───────────────────────────────────────────────────────────────


async def test_attach_opens_a_shell_in_the_task(tmp_path, monkeypatch, capsys):
    execs: list[list[str]] = []
    monkeypatch.setattr(luxor_env.os, "execvp", lambda _, argv: execs.append(argv))
    monkeypatch.setattr(luxor_env.shutil, "which", lambda _: "/bin/luxor")
    use(monkeypatch, Luxor())
    for name, kwargs in (
        ("native", {}),
        ("docker", {"runtime": "docker", "workdir": "/srv"}),
        ("compose", {"compose": COMPOSE_YAML}),
    ):
        env = native_env(tmp_path / name, **kwargs)
        await env.start(force_build=False)
        await env.attach()
    assert [argv[:-1] for argv in execs] == [["luxor", "sandbox", "ssh", "sess-1", "--", "-t"]] * 3
    assert "luxor sandbox terminate sess-1" in capsys.readouterr().out
    native, docker, compose = (argv[-1] for argv in execs)
    assert native == "cd /app; exec bash"
    assert docker == "exec sudo docker exec -it -w /srv main bash"
    assert "label=com.docker.compose.service=main" in compose

    monkeypatch.setattr(luxor_env.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="needs the luxor CLI"):
        await env.attach()

"""Harbor environment backed by Luxor Sandbox VMs.

Each trial gets one Luxor session (a full Ubuntu VM). Luxor cannot boot OCI
images, so the task's container runs under Docker inside the VM: prebuilt
``docker_image`` tasks are pulled, Dockerfile tasks are built in the VM, and
every Harbor operation is routed to that container with ``docker exec`` /
``docker cp``. Tasks with ``environment/docker-compose.yaml`` (or
``extra_docker_compose``) run their whole stack with ``docker compose`` in the
VM instead, through Harbor's shared ``DinDComposeOps`` layer.

Use with ``harbor run -e luxor_harbor:LuxorEnvironment``; the earlier
``tenki_harbor:TenkiEnvironment`` still works. Auth comes from
``LUXOR_API_KEY`` (or ``LUXOR_AUTH_TOKEN``), else ``TENKI_API_KEY`` (or
``TENKI_AUTH_TOKEN``).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import posixpath
import re
import shlex
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, override
from uuid import uuid4

from harbor.constants import MAIN_SERVICE_NAME
from harbor.environments.base import BaseEnvironment, ExecResult, SandboxBuildFailedError
from harbor.environments.capabilities import (
    EnvironmentCapabilities,
    EnvironmentResourceCapabilities,
)
from harbor.environments.compose_service_ops import ComposeServiceOpsMixin
from harbor.environments.definition import (
    COMPOSE_FILE_NAME,
    require_agent_environment_definition,
    should_use_prebuilt_docker_image,
)
from harbor.environments.dind_compose import DinDComposeOps
from harbor.environments.docker import (
    COMPOSE_BUILD_PATH,
    COMPOSE_EGRESS_CONTROL_PATH,
    COMPOSE_NO_NETWORK_PATH,
    COMPOSE_PREBUILT_PATH,
    ENV_COMPOSE_NAME,
    RESOURCES_COMPOSE_NAME,
    self_bind_mount,
    write_env_compose_file,
    write_mounts_compose_file,
    write_resources_compose_file,
)
from harbor.environments.docker.compose_env import (
    ComposeInfraEnvVars,
    legacy_log_mount_env_vars,
    merge_compose_env,
)
from harbor.environments.tar_transfer import extract_dir_from_file, pack_dir_to_file
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.trial.config import ResourceMode, ServiceVolumeConfig
from tenki import AsyncSandbox, CommandTimeoutError

from tenki_harbor import egress

CONTAINER = "main"
SNAPSHOT_ENV_VAR = "TENKI_HARBOR_SNAPSHOT_ID"
# Read before SNAPSHOT_ENV_VAR.
LUXOR_SNAPSHOT_ENV_VAR = "LUXOR_HARBOR_SNAPSHOT_ID"
# Same names the tenki SDK resolves credentials from, in the same order.
_AUTH_ENV_VARS = ("LUXOR_AUTH_TOKEN", "LUXOR_API_KEY", "TENKI_AUTH_TOKEN", "TENKI_API_KEY")
# LUXOR_API_KEY may hold a Luxor Mining Pool key, so only these prefixes count.
_LUXOR_API_KEY_PREFIXES = ("lx_", "tk_")
HARBOR_DIR = "/home/tenki/.harbor"
XFER_DIR = f"{HARBOR_DIR}/xfer"
BUILD_DIR = f"{HARBOR_DIR}/build"
COMPOSE_DIR = f"{HARBOR_DIR}/compose"
COMPOSE_PROJECT_DIR = f"{HARBOR_DIR}/environment"
COMPOSE_PROJECT_NAME = "harbor"
MOUNTS_COMPOSE_NAME = "docker-compose-mounts.json"

TENKI_MAX_CPUS = 16
TENKI_MIN_MEMORY_MB = 512
TENKI_MAX_MEMORY_MB = 65536
TENKI_MIN_DISK_GB = 5
TENKI_MAX_DISK_GB = 100
DEFAULT_CPUS = 2
DEFAULT_MEMORY_MB = 4096
# Docker keeps both the compressed and the extracted layers, so a large
# image (Terminal-Bench's CUDA ones are ~9 GB compressed) needs ~3x its size.
DEFAULT_DISK_GB = 50
IMAGE_DISK_HEADROOM_GB = 30

DEFAULT_MAX_DURATION_SEC = 2 * 3600
READY_TIMEOUT_SEC = 300
CREATE_CANCEL_GRACE_SEC = 30
BOOTSTRAP_TIMEOUT_SEC = 600
CONTAINER_START_TIMEOUT_SEC = 120
TRANSFER_TIMEOUT_SEC = 600

# Docker hosts and Kubernetes nodes run with overcommit enabled; tasks that
# reserve large virtual allocations up front (e.g. a big malloc) fail without it.
DOCKER_BOOTSTRAP = r"""
set -e
sysctl -qw vm.overcommit_memory=1 || true
if ! command -v docker >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o DPkg::Lock::Timeout=180 update -qq
  apt-get -o DPkg::Lock::Timeout=180 install -y -qq --no-install-recommends \
    docker.io docker-buildx docker-compose-v2 >/dev/null
fi
if ! docker info >/dev/null 2>&1; then
  systemctl start docker >/dev/null 2>&1 || (nohup dockerd >/var/log/dockerd.log 2>&1 &)
fi
for _ in $(seq 90); do
  docker info >/dev/null 2>&1 && exit 0
  sleep 1
done
echo "docker daemon did not become ready" >&2
exit 1
"""

# VMs restored from a snapshot prepared before Compose support have Docker
# but not the Compose plugin.
COMPOSE_BOOTSTRAP = r"""
set -e
docker compose version >/dev/null 2>&1 && exit 0
export DEBIAN_FRONTEND=noninteractive
apt-get -o DPkg::Lock::Timeout=180 update -qq
apt-get -o DPkg::Lock::Timeout=180 install -y -qq --no-install-recommends \
  docker-compose-v2 >/dev/null
docker compose version >/dev/null
"""


def _session_name(session_id: str) -> str:
    name = re.sub(r"[^a-z0-9-]+", "-", session_id.lower()).strip("-")
    return name[:63].rstrip("-") or "harbor"


def _env_credential() -> str | None:
    for var in _AUTH_ENV_VARS:
        value = (os.environ.get(var) or "").strip()
        if var == "LUXOR_API_KEY" and not value.startswith(_LUXOR_API_KEY_PREFIXES):
            continue
        if value:
            return value
    return None


def _image_tag(environment_name: str) -> str:
    name = re.sub(r"[^a-z0-9._-]+", "-", environment_name.lower()).strip("-.")
    return f"hb__{name or 'task'}"


class LuxorEnvironment(ComposeServiceOpsMixin, BaseEnvironment):
    """Runs a Harbor task's container (or Compose stack) under Docker inside a Luxor VM.

    Environment kwargs (``--ek key=value``):

    - ``image`` / ``snapshot_id``: start the VM from a Luxor image or snapshot
      instead of the default base. ``luxor-harbor prepare`` builds a snapshot
      with Docker installed; ``LUXOR_HARBOR_SNAPSHOT_ID`` (or
      ``TENKI_HARBOR_SNAPSHOT_ID``) sets it by default.
    - ``disk_size_gb``: VM disk; defaults to the task's storage plus room for
      image layers.
    - ``max_duration_sec``: hard lifetime of the VM, so a crashed Harbor run
      cannot leak it. Must cover build + agent + verifier time.
    - ``base_url``: Luxor API endpoint override.
    """

    def __init__(
        self,
        *args: Any,
        image: str | None = None,
        snapshot_id: str | None = None,
        disk_size_gb: int | None = None,
        max_duration_sec: int = DEFAULT_MAX_DURATION_SEC,
        base_url: str | None = None,
        network_policy: NetworkPolicy | None = None,
        phase_network_policies: Sequence[NetworkPolicy] = (),
        **kwargs: Any,
    ):
        if image and snapshot_id:
            raise ValueError("Pass at most one of image and snapshot_id.")
        if not image and not snapshot_id:
            snapshot_id = (
                os.environ.get(LUXOR_SNAPSHOT_ENV_VAR) or os.environ.get(SNAPSHOT_ENV_VAR) or None
            )
        self._tenki_image = image
        self._snapshot_id = snapshot_id
        self._disk_size_gb_override = disk_size_gb
        self._max_duration_sec = int(max_duration_sec)
        self._base_url = base_url
        self._sandbox: AsyncSandbox | None = None
        # Decided before super().__init__, which validates policies against capabilities.
        self._egress_sidecar = egress.requires_sidecar(
            [network_policy or NetworkPolicy(), *phase_network_policies]
        )
        super().__init__(
            *args,
            network_policy=network_policy,
            phase_network_policies=phase_network_policies,
            **kwargs,
        )
        self._compose = _LuxorCompose(self) if self._uses_compose else None

    @staticmethod
    @override
    def type() -> str:
        return "tenki"

    @property
    @override
    def _uses_compose(self) -> bool:
        return (self.environment_dir / COMPOSE_FILE_NAME).exists() or bool(
            self.extra_docker_compose_paths
        )

    @property
    @override
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(
            disable_internet=True,
            dynamic_network_policy=True,
            docker_compose=self._uses_compose,
            **egress.allowlist_capabilities(self._egress_sidecar),
        )

    @classmethod
    @override
    def resource_capabilities(cls) -> EnvironmentResourceCapabilities:
        # The VM is sized to the task, so its size is a hard ceiling; fractional
        # cpus round up to whole cores.
        return EnvironmentResourceCapabilities(
            cpu_limit=True, memory_limit=True, fractional_cpus=True
        )

    @classmethod
    @override
    def preflight(cls) -> None:
        if _env_credential() is None:
            raise SystemExit(
                "Luxor requires LUXOR_API_KEY (or LUXOR_AUTH_TOKEN); "
                "TENKI_API_KEY and TENKI_AUTH_TOKEN also work. "
                "Create a key at https://tenki.cloud/docs/account/api-keys."
            )

    @override
    def _validate_definition(self) -> None:
        if self._uses_compose:
            return
        require_agent_environment_definition(
            self.environment_dir,
            docker_image=self.task_env_config.docker_image,
        )

    # ── Resources ────────────────────────────────────────────────────────

    def _vm_cpus(self) -> int:
        cpus = math.ceil(self._effective_cpus or DEFAULT_CPUS)
        if cpus > TENKI_MAX_CPUS:
            raise ValueError(f"Task asks for {cpus} CPUs; Luxor VMs have at most {TENKI_MAX_CPUS}.")
        return max(cpus, 1)

    def _vm_memory_mb(self) -> int:
        memory_mb = self._effective_memory_mb or DEFAULT_MEMORY_MB
        if memory_mb > TENKI_MAX_MEMORY_MB:
            raise ValueError(
                f"Task asks for {memory_mb} MB of memory; "
                f"Luxor VMs have at most {TENKI_MAX_MEMORY_MB} MB."
            )
        return max(memory_mb, TENKI_MIN_MEMORY_MB)

    def _vm_disk_gb(self) -> int:
        if self._disk_size_gb_override is not None:
            disk_gb = int(self._disk_size_gb_override)
        else:
            storage_mb = self._effective_storage_mb
            task_gb = math.ceil(storage_mb / 1024) if storage_mb else 0
            disk_gb = max(DEFAULT_DISK_GB, task_gb + IMAGE_DISK_HEADROOM_GB)
        if disk_gb > TENKI_MAX_DISK_GB:
            raise ValueError(
                f"Task needs a {disk_gb} GB disk; Luxor VMs have at most {TENKI_MAX_DISK_GB} GB."
            )
        return max(disk_gb, TENKI_MIN_DISK_GB)

    # ── Lifecycle ────────────────────────────────────────────────────────

    @override
    async def start(self, force_build: bool) -> None:
        await self._create_sandbox()
        await self._host_shell(
            f"mkdir -p {XFER_DIR} {BUILD_DIR}", timeout_sec=30, privileged=False, check=True
        )
        await self._host_shell(DOCKER_BOOTSTRAP, timeout_sec=BOOTSTRAP_TIMEOUT_SEC, check=True)
        if self._egress_sidecar:
            await self._prepare_egress_sidecar()

        if self._compose is not None:
            await self._compose.start(force_build)
        else:
            docker_image = self.task_env_config.docker_image
            if docker_image and should_use_prebuilt_docker_image(
                self.environment_dir, docker_image=docker_image, force_build=force_build
            ):
                await self._pull_image(docker_image)
                image = docker_image
            else:
                image = await self._build_image()
            await self._run_container(image)

        if self.task_env_config.workdir:
            # cwd="/" because exec would otherwise chdir into the missing workdir.
            await self.exec(
                self._ensure_dirs_command([self.task_env_config.workdir], chmod=False), cwd="/"
            )
        await self.ensure_dirs(self._mount_targets(writable_only=True))
        await self._upload_environment_dir_after_start()

    @override
    async def stop(self, delete: bool) -> None:
        sandbox = self._sandbox
        if sandbox is None:
            return
        if not delete:
            self.logger.warning(
                f"Leaving Luxor session {sandbox.id} running because delete=False; "
                f"it terminates after max_duration_sec={self._max_duration_sec}."
            )
            return
        try:
            await sandbox.close_if_open()
        except Exception as exc:
            self.logger.warning(f"Failed to terminate Luxor session {sandbox.id}: {exc}")
        finally:
            self._sandbox = None

    async def _create_sandbox(self) -> None:
        create_kwargs: dict[str, Any] = {
            "name": _session_name(self.session_id),
            "cpu_cores": self._vm_cpus(),
            "memory_mb": self._vm_memory_mb(),
            "disk_size_gb": self._vm_disk_gb(),
            "max_duration": self._max_duration_sec,
            "metadata": {
                "harbor_session_id": self.session_id,
                "harbor_environment": self.environment_name,
            },
            "tags": ["harbor"],
            "wait": False,
        }
        if self._tenki_image:
            create_kwargs["image"] = self._tenki_image
        if self._snapshot_id:
            create_kwargs["snapshot_id"] = self._snapshot_id
        if self._base_url:
            create_kwargs["base_url"] = self._base_url

        # A cancelled trial still runs stop(); keep the handle so it can terminate the VM.
        create_task = asyncio.create_task(AsyncSandbox.create(**create_kwargs))
        try:
            self._sandbox = await asyncio.shield(create_task)
        except asyncio.CancelledError:
            try:
                self._sandbox = await asyncio.wait_for(create_task, CREATE_CANCEL_GRACE_SEC)
            except BaseException:
                create_task.cancel()
            raise
        self.logger.debug(f"Created Luxor session {self._sandbox.id}")
        await self._sandbox.wait_ready(timeout=READY_TIMEOUT_SEC)

    async def _pull_image(self, image: str) -> None:
        result = await self._host_exec(
            ["docker", "pull", "-q", image],
            timeout_sec=round(self.task_env_config.build_timeout_sec),
        )
        if result.return_code != 0:
            raise RuntimeError(f"docker pull {image} failed: {_tail(result)}")

    async def _build_image(self) -> str:
        tag = _image_tag(self.environment_name)
        staged = await self._stage_dir_archive(self.environment_dir)
        await self._host_shell(
            f"rm -rf {BUILD_DIR} && mkdir -p {BUILD_DIR} "
            f"&& tar -xf {shlex.quote(staged)} -C {BUILD_DIR} && rm -f {shlex.quote(staged)}",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )
        result = await self._host_exec(
            ["docker", "build", "-t", tag, BUILD_DIR],
            timeout_sec=round(self.task_env_config.build_timeout_sec),
        )
        if result.return_code != 0:
            raise SandboxBuildFailedError(f"docker build failed: {_tail(result)}")
        return tag

    async def _run_container(self, image: str) -> None:
        stale = [CONTAINER, egress.SIDECAR_CONTAINER] if self._egress_sidecar else [CONTAINER]
        await self._host_shell(
            f"docker rm -f {' '.join(stale)} >/dev/null 2>&1 || true", timeout_sec=60
        )
        run = ["docker", "run", "-d", "--name", CONTAINER]
        if self._egress_sidecar:
            await self._start_egress_sidecar()
            run += egress.network_args()
        result = await self._host_exec(
            [*run, image, "sh", "-c", "sleep infinity"], timeout_sec=CONTAINER_START_TIMEOUT_SEC
        )
        if result.return_code != 0:
            raise RuntimeError(f"docker run failed: {_tail(result)}")
        if not self._egress_sidecar and self.network_policy.network_mode == NetworkMode.NO_NETWORK:
            await self._apply_network_policy(self.network_policy)

    # ── Egress control ───────────────────────────────────────────────────
    #
    # Allowlists run Harbor's egress-control sidecar (see egress.py); task
    # containers share its network namespace. Tasks that only use public and
    # no-network skip it.

    async def _prepare_egress_sidecar(self) -> None:
        result = await self._host_shell(
            egress.ensure_image_script(),
            timeout_sec=round(self.task_env_config.build_timeout_sec),
        )
        if result.return_code != 0:
            raise RuntimeError(f"Building the egress-control sidecar failed: {_tail(result)}")
        if self.network_policy.network_mode != NetworkMode.PUBLIC:
            return
        probe = await self._host_exec(egress.kernel_probe_argv(), timeout_sec=60)
        if probe.return_code != 0:
            raise RuntimeError(
                "This Luxor VM cannot enforce network allowlists: the egress-control "
                f"sidecar's nftables rules failed to load ({_tail(probe).strip()})."
            )

    async def _start_egress_sidecar(self) -> None:
        result = await self._host_exec(
            egress.run_sidecar_argv(self.network_policy), timeout_sec=CONTAINER_START_TIMEOUT_SEC
        )
        if result.return_code != 0:
            raise RuntimeError(f"Starting the egress-control sidecar failed: {_tail(result)}")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + egress.SIDECAR_READY_TIMEOUT_SEC
        while True:
            try:
                check = await self._host_shell(
                    egress.ready_check_script(), timeout_sec=egress.SIDECAR_READY_CHECK_TIMEOUT_SEC
                )
                code = check.return_code
            except RuntimeError:  # the check itself timed out
                code = 1
            if code == 0:
                return
            if code != 1 or loop.time() >= deadline:
                break
            await asyncio.sleep(egress.SIDECAR_READY_POLL_SEC)
        logs = await self._host_exec(egress.logs_argv(), timeout_sec=60)
        state = "stopped" if code != 1 else "was not ready in time"
        raise RuntimeError(
            f"The egress-control sidecar {state} before applying the initial network "
            f"policy: {_tail(logs)}"
        )

    @override
    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        if self._compose is not None:
            await self._compose.apply_network_policy(network_policy)
            return
        if self._egress_sidecar:
            result = await self._host_exec(egress.apply_policy_argv(network_policy), timeout_sec=60)
            if result.return_code != 0:
                raise RuntimeError(f"Failed to apply network policy: {_tail(result)}")
            return
        # Without the sidecar the container is on the default bridge;
        # no-network detaches it, leaving only loopback.
        match network_policy.network_mode:
            case NetworkMode.NO_NETWORK:
                argv = ["docker", "network", "disconnect", "bridge", CONTAINER]
            case NetworkMode.PUBLIC:
                argv = ["docker", "network", "connect", "bridge", CONTAINER]
            case _:
                raise ValueError(f"Luxor cannot enforce network_mode={network_policy.network_mode}")
        result = await self._host_exec(argv, timeout_sec=60)
        already = "is not connected" in (result.stderr or "") or "already exists" in (
            result.stderr or ""
        )
        if result.return_code != 0 and not already:
            raise RuntimeError(f"Failed to apply network policy: {_tail(result)}")

    # ── Exec ─────────────────────────────────────────────────────────────

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self._compose is not None:
            return await self._compose.exec(
                command,
                cwd=cwd or self.task_env_config.workdir,
                env=self._merge_env(env),
                timeout_sec=timeout_sec,
                user=self._resolve_user(user),
            )
        argv = ["docker", "exec"]
        if workdir := cwd or self.task_env_config.workdir:
            argv += ["-w", workdir]
        for key, value in (self._merge_env(env) or {}).items():
            argv += ["-e", f"{key}={value}"]
        if (resolved_user := self._resolve_user(user)) is not None:
            argv += ["-u", str(resolved_user)]
        argv += [CONTAINER, "bash", "-c", command]
        return await self._host_exec(argv, timeout_sec=timeout_sec)

    def _require_sandbox(self) -> AsyncSandbox:
        if self._sandbox is None:
            raise RuntimeError("Luxor session not started. Call start() first.")
        return self._sandbox

    async def _host_exec(
        self,
        argv: list[str],
        *,
        timeout_sec: int | None = None,
        privileged: bool = True,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Run argv on the VM itself (root by default, for Docker access)."""
        sandbox = self._require_sandbox()
        # Luxor applies a 30s default when no timeout is passed; Harbor's None means unbounded.
        budget = timeout_sec or self._max_duration_sec
        try:
            result = await sandbox.exec(*argv, timeout=budget, privileged=privileged, env=env)
        except CommandTimeoutError as exc:
            raise RuntimeError(f"Command timed out after {budget} seconds") from exc
        if result.timed_out:
            raise RuntimeError(f"Command timed out after {budget} seconds")
        return ExecResult(
            stdout=result.stdout_text or None,
            stderr=result.stderr_text or None,
            return_code=result.exit_code,
        )

    async def _host_shell(
        self,
        script: str,
        *,
        timeout_sec: int | None = None,
        privileged: bool = True,
        check: bool = False,
    ) -> ExecResult:
        result = await self._host_exec(
            ["bash", "-c", script], timeout_sec=timeout_sec, privileged=privileged
        )
        if check and result.return_code != 0:
            raise RuntimeError(f"Luxor VM command failed: {_tail(result)}")
        return result

    # ── File transfer ────────────────────────────────────────────────────
    #
    # Luxor's file API only reaches /home/tenki, so every transfer is two hops:
    # local <-> XFER_DIR on the VM (Luxor fs), then XFER_DIR <-> container (docker cp).

    def _staging_path(self, suffix: str = "") -> str:
        return f"{XFER_DIR}/{uuid4().hex}{suffix}"

    async def _stage_dir_archive(self, source_dir: Path | str) -> str:
        staged = self._staging_path(".tar")
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "upload.tar"
            pack_dir_to_file(source_dir, archive, compress=False)
            await self._require_sandbox().fs.upload(archive, staged)
        return staged

    @override
    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        if self._compose is not None:
            await self._compose.upload_file(source_path, target_path)
            return
        staged = self._staging_path()
        await self._require_sandbox().fs.upload(source_path, staged)
        parent = posixpath.dirname(target_path) or "/"
        await self._host_shell(
            f"docker exec {CONTAINER} mkdir -p {shlex.quote(parent)} "
            f"&& docker cp {shlex.quote(staged)} {CONTAINER}:{shlex.quote(target_path)}; "
            f"rc=$?; rm -f {shlex.quote(staged)}; exit $rc",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )

    @override
    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        if self._compose is not None:
            await self._compose.upload_dir(source_dir, target_dir)
            return
        staged = await self._stage_dir_archive(source_dir)
        await self._host_shell(
            f"docker exec {CONTAINER} mkdir -p {shlex.quote(target_dir)} "
            f"&& docker cp - {CONTAINER}:{shlex.quote(target_dir)} < {shlex.quote(staged)}; "
            f"rc=$?; rm -f {shlex.quote(staged)}; exit $rc",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )

    @override
    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        if self._compose is not None:
            await self._compose.download_file(source_path, target_path)
            return
        staged = self._staging_path()
        await self._host_shell(
            f"docker cp {CONTAINER}:{shlex.quote(source_path)} {shlex.quote(staged)} "
            f"&& chmod a+r {shlex.quote(staged)}",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )
        try:
            Path(target_path).parent.mkdir(parents=True, exist_ok=True)
            await self._require_sandbox().fs.download(staged, target_path)
        finally:
            await self._host_shell(f"rm -f {shlex.quote(staged)}", timeout_sec=60)

    @override
    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        if self._compose is not None:
            await self._compose.download_dir(source_dir, target_dir)
            return
        staged = self._staging_path(".tar")
        source = source_dir.rstrip("/") or "/"
        await self._host_shell(
            f"docker cp {CONTAINER}:{shlex.quote(source + '/.')} - > {shlex.quote(staged)}",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "download.tar"
                await self._require_sandbox().fs.download(staged, archive)
                extract_dir_from_file(archive, target_dir)
        finally:
            await self._host_shell(f"rm -f {shlex.quote(staged)}", timeout_sec=60)

    # ── Compose services ─────────────────────────────────────────────────

    @override
    def _compose_service_transport(self, service: str | None) -> _LuxorCompose:
        if self._compose is None:
            raise self._compose_unsupported(service)
        return self._compose


class _LuxorCompose(DinDComposeOps):
    """Runs a Compose task stack with ``docker compose`` on the Luxor VM.

    Files follow Harbor's DinD layout: Harbor's compose templates and generated
    overrides in COMPOSE_DIR, the task's environment/ in COMPOSE_PROJECT_DIR,
    and log mounts bound at the same path on the VM as in ``main``.
    """

    _SELF_BIND_LOG_DIRS = True
    # Matches the single-container path; a login shell would reset image-defined PATH.
    _MAIN_LOGIN_SHELL = False
    _CP_FILE_TIMEOUT_SEC = TRANSFER_TIMEOUT_SEC
    _CP_DIR_TIMEOUT_SEC = TRANSFER_TIMEOUT_SEC

    def __init__(self, env: LuxorEnvironment):
        self._env = env
        self._use_prebuilt = False
        self._compose_env: dict[str, str] = {}
        self._main_container: str | None = None
        self._detached_networks: dict[str, list[str]] = {}
        # With an allowlist in any phase, the egress-control sidecar enforces
        # every policy, replacing the no-network override and network detaching.
        self._egress = env._egress_sidecar
        self._egress_services: list[str] = []
        # Harbor passes every policy a trial will switch to, so a stack that is
        # never public can use Harbor's no-network override from creation on.
        policies = [env.network_policy, *env._phase_network_policies]
        self._static_no_network = not self._egress and all(
            p.network_mode == NetworkMode.NO_NETWORK for p in policies
        )

    # ── DinDComposeOps primitives ────────────────────────────────────────

    @override
    async def _compose_exec(
        self, subcommand: list[str], timeout_sec: int | None = None
    ) -> ExecResult:
        argv = [
            "docker",
            "compose",
            "--project-name",
            COMPOSE_PROJECT_NAME,
            "--project-directory",
            COMPOSE_PROJECT_DIR,
            *self._compose_file_flags(),
            *subcommand,
        ]
        return await self._env._host_exec(argv, timeout_sec=timeout_sec, env=self._compose_env)

    @override
    async def _host_exec(self, command: str, timeout_sec: int | None = None) -> ExecResult:
        return await self._env._host_shell(command, timeout_sec=timeout_sec)

    @override
    async def _stage_file_to_host(self, source_path: Path | str, host_path: str) -> None:
        staged = self._env._staging_path()
        await self._env._require_sandbox().fs.upload(source_path, staged)
        parent = posixpath.dirname(host_path) or "/"
        await self._env._host_shell(
            f"mkdir -p {shlex.quote(parent)} "
            f"&& mv -f {shlex.quote(staged)} {shlex.quote(host_path)}",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )

    @override
    async def _stage_dir_to_host(self, source_dir: Path | str, host_dir: str) -> None:
        staged = await self._env._stage_dir_archive(source_dir)
        await self._env._host_shell(
            f"mkdir -p {shlex.quote(host_dir)} && tar -xf {shlex.quote(staged)} "
            f"-C {shlex.quote(host_dir)}; rc=$?; rm -f {shlex.quote(staged)}; exit $rc",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )

    @override
    async def _fetch_file_from_host(self, host_path: str, target_path: Path | str) -> None:
        staged = self._env._staging_path()
        await self._env._host_shell(
            f"cp {shlex.quote(host_path)} {shlex.quote(staged)} && chmod a+r {shlex.quote(staged)}",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )
        try:
            Path(target_path).parent.mkdir(parents=True, exist_ok=True)
            await self._env._require_sandbox().fs.download(staged, target_path)
        finally:
            await self._env._host_shell(f"rm -f {shlex.quote(staged)}", timeout_sec=60)

    @override
    async def _fetch_dir_from_host(self, host_dir: str, target_dir: Path | str) -> None:
        staged = self._env._staging_path(".tar")
        await self._env._host_shell(
            f"tar -cf {shlex.quote(staged)} -C {shlex.quote(host_dir)} .",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "download.tar"
                await self._env._require_sandbox().fs.download(staged, archive)
                extract_dir_from_file(archive, target_dir)
        finally:
            await self._env._host_shell(f"rm -f {shlex.quote(staged)}", timeout_sec=60)

    # ── Compose files ────────────────────────────────────────────────────

    def _extra_compose_names(self) -> list[str]:
        return [
            f"docker-compose-extra-{index}.yaml"
            for index, _ in enumerate(self._env.extra_docker_compose_paths)
        ]

    def _user_compose_paths(self) -> list[Path]:
        paths = [self._env.environment_dir / COMPOSE_FILE_NAME]
        return [p for p in paths if p.exists()] + list(self._env.extra_docker_compose_paths)

    def _compose_file_flags(self) -> list[str]:
        template = COMPOSE_PREBUILT_PATH if self._use_prebuilt else COMPOSE_BUILD_PATH
        files = [
            f"{COMPOSE_DIR}/{RESOURCES_COMPOSE_NAME}",
            f"{COMPOSE_DIR}/{template.name}",
            f"{COMPOSE_DIR}/{MOUNTS_COMPOSE_NAME}",
        ]
        if (self._env.environment_dir / COMPOSE_FILE_NAME).exists():
            files.append(f"{COMPOSE_PROJECT_DIR}/{COMPOSE_FILE_NAME}")
        files += [f"{COMPOSE_DIR}/{name}" for name in self._extra_compose_names()]
        files.append(f"{COMPOSE_DIR}/{ENV_COMPOSE_NAME}")
        if self._egress:
            files.append(f"{COMPOSE_DIR}/{COMPOSE_EGRESS_CONTROL_PATH.name}")
            if self._egress_services:
                files.append(f"{COMPOSE_DIR}/{egress.SERVICES_COMPOSE_NAME}")
        elif self._static_no_network:
            files.append(f"{COMPOSE_DIR}/{COMPOSE_NO_NETWORK_PATH.name}")
        return [arg for path in files for arg in ("-f", path)]

    def _volumes(self) -> list[ServiceVolumeConfig]:
        # Host paths of the trial don't exist on the VM; bind each mount at its
        # container path instead.
        return [self_bind_mount(m) if m.get("type") == "bind" else m for m in self._env._mounts]

    def _compose_env_vars(self, volumes: list[ServiceVolumeConfig]) -> dict[str, str]:
        env = self._env
        memory_mb = env._effective_memory_mb
        infra = ComposeInfraEnvVars(
            main_image_name=_image_tag(env.environment_name),
            context_dir=COMPOSE_PROJECT_DIR,
            prebuilt_image_name=env.task_env_config.docker_image if self._use_prebuilt else None,
            cpus=env._effective_cpus,
            memory=f"{memory_mb}M" if memory_mb else None,
        ).to_env_dict()
        if self._egress:
            infra["EGRESS_CONTROL_SIDECAR_IMAGE_NAME"] = egress.sidecar_image()
            infra.update(egress.initial_env(env.network_policy))
        infra.update(legacy_log_mount_env_vars(volumes, host_value="target"))
        return merge_compose_env(user_env=env._startup_env(), infra_env=infra, logger=env.logger)

    async def _stage_compose_files(self, volumes: list[ServiceVolumeConfig]) -> None:
        env = self._env
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for template in (COMPOSE_BUILD_PATH, COMPOSE_PREBUILT_PATH, COMPOSE_NO_NETWORK_PATH):
                shutil.copyfile(template, root / template.name)
            for source, name in zip(
                env.extra_docker_compose_paths, self._extra_compose_names(), strict=True
            ):
                shutil.copyfile(source, root / name)
            write_resources_compose_file(
                root / RESOURCES_COMPOSE_NAME,
                cpu_limit=env._resource_limit_value("cpu", auto_mode=ResourceMode.LIMIT),
                memory_limit_mb=env._resource_limit_value("memory", auto_mode=ResourceMode.LIMIT),
            )
            write_mounts_compose_file(root / MOUNTS_COMPOSE_NAME, volumes)
            write_env_compose_file(root / ENV_COMPOSE_NAME, env._startup_env())
            if self._egress:
                shutil.copyfile(
                    COMPOSE_EGRESS_CONTROL_PATH, root / COMPOSE_EGRESS_CONTROL_PATH.name
                )
                if self._egress_services:
                    (root / egress.SERVICES_COMPOSE_NAME).write_text(
                        json.dumps(egress.services_override(self._egress_services), indent=2)
                    )
            await self._stage_dir_to_host(root, COMPOSE_DIR)

    # ── Lifecycle ────────────────────────────────────────────────────────

    async def start(self, force_build: bool) -> None:
        env = self._env
        await env._host_shell(COMPOSE_BOOTSTRAP, timeout_sec=BOOTSTRAP_TIMEOUT_SEC, check=True)
        self._use_prebuilt = should_use_prebuilt_docker_image(
            env.environment_dir,
            docker_image=env.task_env_config.docker_image,
            force_build=force_build,
        )
        if self._egress:
            self._egress_services = egress.controlled_services(self._user_compose_paths())
        volumes = self._volumes()
        self._compose_env = self._compose_env_vars(volumes)
        await self._stage_compose_files(volumes)
        await self._stage_dir_to_host(env.environment_dir, COMPOSE_PROJECT_DIR)
        if sources := [v["source"] for v in volumes if v.get("type") == "bind"]:
            quoted = " ".join(shlex.quote(source) for source in sources)
            await env._host_shell(
                f"mkdir -p {quoted} && chmod 777 {quoted}", timeout_sec=60, check=True
            )

        build_timeout = round(env.task_env_config.build_timeout_sec)
        result = await self._compose_exec(["build"], timeout_sec=build_timeout)
        if result.return_code != 0:
            raise SandboxBuildFailedError(f"docker compose build failed: {_tail(result)}")

        if self._egress:
            await self._up_behind_egress_sidecar(build_timeout)
        elif (
            env.network_policy.network_mode == NetworkMode.NO_NETWORK
            and not self._static_no_network
        ):
            # A later phase needs the network, so main keeps its networks in the
            # config; detach them before anything in main runs.
            await self._compose_checked(["up", "--no-start"], build_timeout)
            await self._detach_main()
            await self._compose_checked(["up", "--detach", "--no-recreate"], build_timeout)
            if await self._main_networks():
                raise RuntimeError(
                    "docker compose reattached main to a network; cannot enforce no-network"
                )
        else:
            await self._compose_checked(["up", "--detach"], build_timeout)
        await self._wait_for_main()

    async def _up_behind_egress_sidecar(self, timeout_sec: int) -> None:
        # Controlled services depend on the sidecar being healthy, which it only
        # is once its initial policy is in place; --wait also covers the sidecar
        # when no service depends on it.
        result = await self._compose_exec(["up", "--detach", "--wait"], timeout_sec=timeout_sec)
        if result.return_code == 0:
            return
        logs = await self._compose_exec(
            ["logs", "--no-color", "--tail", "50", egress.SIDECAR_CONTAINER], timeout_sec=60
        )
        raise RuntimeError(
            f"docker compose up failed: {_tail(result)}\n"
            f"egress-control sidecar logs:\n{_tail(logs)}"
        )

    async def _compose_checked(self, subcommand: list[str], timeout_sec: int) -> None:
        result = await self._compose_exec(subcommand, timeout_sec=timeout_sec)
        if result.return_code != 0:
            raise RuntimeError(f"docker compose {' '.join(subcommand)} failed: {_tail(result)}")

    async def _wait_for_main(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + CONTAINER_START_TIMEOUT_SEC
        while True:
            result = await self._compose_exec(
                ["exec", "-T", MAIN_SERVICE_NAME, "true"], timeout_sec=30
            )
            if result.return_code == 0:
                return
            if loop.time() >= deadline:
                raise RuntimeError(f"main service is not running: {_tail(result)}")
            await asyncio.sleep(2)

    # ── Network policy ───────────────────────────────────────────────────

    async def apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        if self._egress:
            result = await self._compose_exec(
                ["exec", "-T", egress.SIDECAR_CONTAINER, *egress.policy_command(network_policy)],
                timeout_sec=60,
            )
            if result.return_code != 0:
                raise RuntimeError(f"Failed to apply network policy: {_tail(result)}")
            return
        match network_policy.network_mode:
            case NetworkMode.NO_NETWORK:
                await self._detach_main()
            case NetworkMode.PUBLIC:
                await self._reattach_main()
            case _:
                raise ValueError(f"Luxor cannot enforce network_mode={network_policy.network_mode}")

    async def _main_id(self) -> str:
        if self._main_container is None:
            result = await self._compose_exec(["ps", "--all", "--quiet", MAIN_SERVICE_NAME], 60)
            container = (result.stdout or "").strip()
            if result.return_code != 0 or not container:
                raise RuntimeError(f"Cannot find the main service container: {_tail(result)}")
            self._main_container = container
        return self._main_container

    async def _main_networks(self) -> dict[str, list[str]]:
        """Networks main is attached to, with its aliases on each."""
        result = await self._env._host_exec(
            [
                "docker",
                "inspect",
                "-f",
                "{{json .NetworkSettings.Networks}}",
                await self._main_id(),
            ],
            timeout_sec=60,
        )
        if result.return_code != 0:
            raise RuntimeError(f"docker inspect main failed: {_tail(result)}")
        networks = json.loads(result.stdout or "null") or {}
        return {
            name: list((endpoint or {}).get("Aliases") or [])
            for name, endpoint in networks.items()
            if name != "none"
        }

    async def _detach_main(self) -> None:
        container = await self._main_id()
        for name, aliases in (await self._main_networks()).items():
            await self._docker_network(["disconnect", name, container])
            self._detached_networks[name] = aliases

    async def _reattach_main(self) -> None:
        if self._static_no_network:
            raise RuntimeError("main was started without a network and cannot be made public")
        container = await self._main_id()
        for name, aliases in list(self._detached_networks.items()):
            await self._docker_network(
                ["connect", *(f"--alias={alias}" for alias in aliases), name, container]
            )
            del self._detached_networks[name]

    async def _docker_network(self, args: list[str]) -> None:
        result = await self._env._host_exec(["docker", "network", *args], timeout_sec=60)
        if result.return_code != 0:
            raise RuntimeError(f"Failed to apply network policy: {_tail(result)}")


# The name this class was published under; existing commands and configs use it.
TenkiEnvironment = LuxorEnvironment


def _tail(result: ExecResult, limit: int = 2000) -> str:
    output = "\n".join(part for part in (result.stdout, result.stderr) if part)
    return output[-limit:] or f"exit code {result.return_code}"

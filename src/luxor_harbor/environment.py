"""Harbor environment backed by Luxor Sandbox VMs.

Each trial gets one Luxor session, a full VM. A single-container task with open
network access boots its image as the VM (see native.py), either the prebuilt
``docker_image`` or a template built from its Dockerfile (see dockerfile.py).
Everything else runs under Docker inside an Ubuntu VM: images are pulled or built
in the VM, and every Harbor operation is routed to that container with
``docker exec`` / ``docker cp``.
Tasks with ``environment/docker-compose.yaml`` (or ``extra_docker_compose``)
run their whole stack with ``docker compose`` in the VM instead, through
Harbor's shared ``DinDComposeOps`` layer.

Use with ``harbor run -e luxor_harbor:LuxorEnvironment``. Auth comes from
``LUXOR_AUTH_TOKEN`` or ``LUXOR_API_KEY``.
"""

from __future__ import annotations

import asyncio
import difflib
import inspect
import itertools
import json
import logging
import math
import os
import posixpath
import random
import re
import shlex
import shutil
import tempfile
from collections.abc import Sequence
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import Any, override
from uuid import UUID, uuid4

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
from luxor_ai import (
    AsyncClient,
    AsyncSandbox,
    CapabilityUnavailableError,
    CapacityUnavailableError,
    CommandTimeoutError,
    ContainerImageError,
    ContainerImageNotReadyError,
    CreateContainerImage,
    InvalidStateError,
    QuotaExceededError,
    RateLimitedError,
    RegistryImageNotFoundError,
    SandboxError,
    SessionNotFoundError,
    SessionTerminatedError,
    TemplateBuildFailedError,
    TemplateRuntimeFailedError,
    UnavailableError,
    WaitReadyFailedError,
)

from luxor_harbor import egress
from luxor_harbor.dockerfile import build_log_tail, start_build, template_name
from luxor_harbor.native import NativeContainer, NativeUnsupportedError, uses_reserved_port

CONTAINER = "main"
SNAPSHOT_ENV_VAR = "LUXOR_HARBOR_SNAPSHOT_ID"
# The SDK resolves credentials from these first, in this order.
_AUTH_ENV_VARS = ("LUXOR_AUTH_TOKEN", "LUXOR_API_KEY")
# LUXOR_API_KEY may hold a Luxor Mining Pool key, so only these prefixes count.
_LUXOR_API_KEY_PREFIXES = ("lx_", "tk_")
# Under the VM user's home, the only place Luxor's file API reaches.
HARBOR_DIR_NAME = ".harbor"
COMPOSE_PROJECT_NAME = "harbor"
MOUNTS_COMPOSE_NAME = "docker-compose-mounts.json"

VM_MAX_CPUS = 16
VM_MIN_MEMORY_MB = 512
VM_MAX_MEMORY_MB = 65536
VM_MIN_DISK_GB = 5
VM_MAX_DISK_GB = 100
DEFAULT_CPUS = 2
DEFAULT_MEMORY_MB = 4096
# Docker keeps both the compressed and the extracted layers, so a large
# image (Terminal-Bench's CUDA ones are ~9 GB compressed) needs ~3x its size.
DEFAULT_DISK_GB = 50
IMAGE_DISK_HEADROOM_GB = 30

# A VM booted from the task's image holds it unpacked, which Luxor caps at 10 GB.
# Luxor takes longer to prepare an image for a bigger disk, so don't oversize it.
NATIVE_IMAGE_HEADROOM_GB = 10
NATIVE_DEFAULT_STORAGE_GB = 10

DEFAULT_MAX_DURATION_SEC = 2 * 3600
READY_TIMEOUT_SEC = 300
# Booting the task's image takes seconds, so with Docker to fall back on give up sooner.
NATIVE_READY_TIMEOUT_SEC = 90
# Harbor cuts start() off at build_timeout_sec; stop waiting just before, to say why.
START_MARGIN_SEC = 10
MAX_CREATE_RETRY_WAIT_SEC = 30
CREATE_TIMEOUT_SEC = 30
FIND_TIMEOUT_SEC = 5
FIND_DELAYS_SEC = (0, 1, 2)
CLOSE_TIMEOUT_SEC = 4
CLOSE_ATTEMPTS = 3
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


# Image problems Docker in the VM would hit too, so retrying there only hides them.
_FATAL_IMAGE_CODES = {
    "IMAGE_NOT_FOUND",
    "IMAGE_UNAUTHORIZED",
    "IMAGE_PLATFORM_UNSUPPORTED",
    "IMAGE_REGISTRY_AUTH_FAILED",
    "IMAGE_REGISTRY_CREDENTIAL_AMBIGUOUS",
    "IMAGE_REGISTRY_CREDENTIAL_MISSING",
}
# What to do about them in Harbor's terms.
_IMAGE_HINTS = {
    "IMAGE_REGISTRY_CREDENTIAL_MISSING": "If the image is private, add a login for its registry "
    "with `luxor registry credential add`.",
    "IMAGE_REGISTRY_AUTH_FAILED": "Replace the login with `luxor registry credential update`.",
    "IMAGE_REGISTRY_CREDENTIAL_AMBIGUOUS": "Pass --ek registry_credential=ID with an ID from "
    "`luxor registry credential list`.",
}
# Workspace limits on prepared images; Docker in the VM doesn't count toward them.
_IMAGE_LIMIT_CODES = ("IMAGE_TEMPLATE_LIMIT_REACHED", "STORAGE_LIMIT_REACHED")


_reported_fallbacks: set[str] = set()


class ImagePullError(RuntimeError):
    """Docker in the VM couldn't pull the task's image."""


class Runtime(StrEnum):
    """How a task's container runs on the VM."""

    AUTO = "auto"
    NATIVE = "native"
    DOCKER = "docker"


def _docker_can_run(exc: Exception) -> bool:
    """Whether a failed native start is worth repeating with Docker in the VM."""
    match exc:
        case ContainerImageError():
            return exc.code not in _FATAL_IMAGE_CODES
        case QuotaExceededError():
            return any(code in str(exc) for code in _IMAGE_LIMIT_CODES)
        case _:
            return isinstance(
                exc,
                NativeUnsupportedError
                | TemplateBuildFailedError
                | CapabilityUnavailableError
                | UnavailableError,
            )


def _frees_up(exc: Exception) -> bool:
    """Whether a refused create works once other sandboxes end or time passes."""
    return isinstance(exc, RateLimitedError | CapacityUnavailableError) or (
        isinstance(exc, QuotaExceededError) and "concurrent" in str(exc).lower()
    )


def _boot_failure(image: str, exc: Exception) -> str:
    # The server words this one for its API.
    reason = str(exc).replace("; set container_image.credential_id", "")
    message = f"Luxor can't boot {image} directly: {reason}"
    if hint := _IMAGE_HINTS.get(getattr(exc, "code", "")):
        message += f". {hint}"
    if (log := build_log_tail(exc)) and log not in reason:
        message += f"\n{log}"
    return message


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


async def _finish(task: asyncio.Task[Any]) -> bool:
    """Wait until *task* ends, even if the caller is cancelled. Returns whether it was."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    return cancelled


class CreateOutcomeUnknownError(RuntimeError):
    """A create got no answer, and Luxor couldn't say whether a VM came of it."""


class SandboxTerminationError(RuntimeError):
    """The session may still be running. Keep its handle for another attempt."""


class SandboxSession:
    """Own a trial or prepare VM from admission until Luxor accepts its termination."""

    def __init__(self, base_url: str | None = None):
        self.sandbox: AsyncSandbox | None = None
        self._failed_id: str | None = None
        self._base_url = base_url

    @property
    def id(self) -> str | None:
        return self.sandbox.id if self.sandbox is not None else self._failed_id

    async def create(self, **kwargs: Any) -> AsyncSandbox:
        if self.id:
            raise RuntimeError(f"Luxor session {self.id} has not been terminated.")
        # Shield only the admission RPC, not readiness or waits for workspace capacity.
        # Even on cancellation, collect the handle (or the error carrying it) for cleanup.
        task = asyncio.create_task(self._admit(**kwargs))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await _finish(task)
            if not task.cancelled():
                task.exception()
            raise

    async def _admit(self, *, tags: Sequence[str] = (), **kwargs: Any) -> AsyncSandbox:
        create_tag = f"harbor-{uuid4().hex[:24]}"  # Luxor allows 32 characters.
        try:
            async with asyncio.timeout(CREATE_TIMEOUT_SEC):
                self.sandbox = await AsyncSandbox.create(
                    wait=False, allow_inbound=False, tags=[*tags, create_tag], **kwargs
                )
        except WaitReadyFailedError as exc:
            self.sandbox = exc.sandbox
            raise
        except TemplateRuntimeFailedError as exc:
            # This error carries SandboxInfo, not a live SDK handle.
            if exc.sandbox is not None:
                self._failed_id = exc.sandbox.id
            raise
        except (TimeoutError, CommandTimeoutError, UnavailableError) as exc:
            # Luxor may have accepted the create, with only its answer lost.
            message = (
                f"Luxor didn't answer the create request: {str(exc) or 'timed out'}. "
                f"If a sandbox tagged {create_tag} is running, terminate it"
            )
            try:
                self._failed_id = await self._find(create_tag)
            except (SandboxError, TimeoutError):
                raise CreateOutcomeUnknownError(message) from exc
            if self._failed_id:
                raise
            raise type(exc)(message) from exc
        return self.sandbox

    async def _find(self, tag: str) -> str | None:
        """The ID of the VM with *tag*, which can show up a moment after its create failed.

        None means that Luxor has no such VM. Raises if the last lookup failed.
        """
        failure: Exception | None = None
        async with AsyncClient(base_url=self._base_url) as client:
            for delay in FIND_DELAYS_SEC:
                await asyncio.sleep(delay)
                try:
                    async with asyncio.timeout(FIND_TIMEOUT_SEC):
                        found = await client.list(tags=[tag])
                except (SandboxError, TimeoutError) as exc:
                    failure = exc
                    continue
                if found:
                    return found[0].id
                failure = None
        if failure:
            raise failure
        return None

    async def _terminate(self) -> None:
        if self.sandbox is not None:
            await self._close(self.sandbox)
        elif self._failed_id:
            async with AsyncClient(base_url=self._base_url) as client:
                await self._close(await client.get(self._failed_id))

    async def _close(self, sandbox: AsyncSandbox) -> None:
        try:
            if self._failed_id:
                await sandbox.close()
            else:
                await sandbox.close_if_open()
        except InvalidStateError:
            # A previous terminate may have succeeded after its request timed out.
            if (await sandbox.refresh()).state not in {"TERMINATING", "TERMINATED"}:
                raise

    async def close(self) -> None:
        if not self.id:
            return
        try:
            await self._close_with_retries()
        except Exception as exc:
            raise SandboxTerminationError(
                f"Failed to terminate Luxor session {self.id}: {exc}. "
                f"Run: luxor sandbox terminate {self.id}"
            ) from exc
        self.sandbox = None
        self._failed_id = None

    async def _close_with_retries(self) -> None:
        for attempt in range(CLOSE_ATTEMPTS):
            try:
                async with asyncio.timeout(CLOSE_TIMEOUT_SEC):
                    await self._terminate()
                break
            except (SessionTerminatedError, SessionNotFoundError):
                break
            except (TimeoutError, CommandTimeoutError, UnavailableError, RateLimitedError):
                if attempt + 1 == CLOSE_ATTEMPTS:
                    raise
                await asyncio.sleep(0.25 * (attempt + 1))


class LuxorEnvironment(ComposeServiceOpsMixin, BaseEnvironment):
    """Runs a Harbor task on a Luxor VM, booted from the task's image where possible.

    Environment kwargs (``--ek key=value``):

    - ``runtime``: ``auto`` (default) boots the task's image as the VM when Luxor
      has it prepared, and otherwise runs it with Docker in the VM while Luxor
      prepares it for later trials. ``native`` waits for the preparation and
      never uses Docker; ``docker`` always does.
    - ``registry_credential``: ID of the workspace registry credential to pull a
      private ``docker_image`` with, when the workspace has several for its registry.
    - ``image`` / ``snapshot_id``: start the VM that runs Docker from a Luxor
      image or snapshot instead of the default base. ``luxor-harbor prepare`` builds a snapshot
      with Docker installed; ``LUXOR_HARBOR_SNAPSHOT_ID`` sets it by default.
    - ``disk_size_gb``: VM disk; defaults to the task's storage plus room for
      image layers.
    - ``max_duration_sec``: hard lifetime of the VM, so a crashed Harbor run
      cannot leak it. Must cover build + agent + verifier time.
    - ``base_url``: Luxor API endpoint override.
    """

    def __init__(
        self,
        *args: Any,
        runtime: str = Runtime.AUTO,
        registry_credential: str | None = None,
        image: str | None = None,
        snapshot_id: str | None = None,
        disk_size_gb: int | None = None,
        max_duration_sec: int = DEFAULT_MAX_DURATION_SEC,
        base_url: str | None = None,
        network_policy: NetworkPolicy | None = None,
        phase_network_policies: Sequence[NetworkPolicy] = (),
        **kwargs: Any,
    ):
        self._reject_unknown_options(kwargs)
        if image and snapshot_id:
            raise ValueError("Pass at most one of image and snapshot_id.")
        try:
            self._runtime = Runtime(runtime)
        except ValueError:
            raise ValueError(f"runtime={runtime!r} is not one of {', '.join(Runtime)}.") from None
        if registry_credential and self._runtime is Runtime.DOCKER:
            raise ValueError("registry_credential needs runtime=auto or runtime=native.")
        if registry_credential:
            try:
                UUID(registry_credential)
            except ValueError:
                raise ValueError(
                    f"registry_credential={registry_credential!r} is not a credential ID. "
                    "`luxor registry credential list` shows them."
                ) from None
        self._registry_credential = registry_credential
        self._custom_vm = bool(image or snapshot_id)
        if not image and not snapshot_id:
            snapshot_id = os.environ.get(SNAPSHOT_ENV_VAR) or None
        self._luxor_image = image
        self._snapshot_id = snapshot_id
        self._disk_size_gb_override = disk_size_gb
        self._max_duration_sec = int(max_duration_sec)
        self._base_url = base_url
        self._session = SandboxSession(base_url)
        self._harbor_dir: str | None = None
        self._native: NativeContainer | None = None
        self._image_preparing = False
        self._start_deadline = math.inf
        # Kept before super().__init__, which validates them against capabilities.
        self._requested_policies = [network_policy or NetworkPolicy(), *phase_network_policies]
        super().__init__(
            *args,
            network_policy=network_policy,
            phase_network_policies=phase_network_policies,
            **kwargs,
        )
        self._compose = _LuxorCompose(self) if self._uses_compose else None
        if self._runtime is Runtime.NATIVE and (blocker := self._native_blocker()):
            raise ValueError(f"runtime=native can't run this task: {blocker}.")

    @classmethod
    def _reject_unknown_options(cls, kwargs: dict[str, Any]) -> None:
        # Harbor's own arguments also arrive as kwargs; its base class ignores the rest.
        harbor = {*inspect.signature(BaseEnvironment.__init__).parameters}
        unknown = sorted(kwargs.keys() - harbor - {"suppress_override_warnings"})
        if not unknown:
            return
        parameters = inspect.signature(cls.__init__).parameters.values()
        options = [p.name for p in parameters if p.kind is p.KEYWORD_ONLY and p.name not in harbor]
        guess = difflib.get_close_matches(unknown[0], options, n=1)
        raise ValueError(
            f"Unknown option {unknown[0]!r}."
            + (f" Did you mean {guess[0]!r}?" if guess else "")
            + f" Luxor's options are {', '.join(options)}."
        )

    @staticmethod
    @override
    def type() -> str:
        return "luxor"

    @property
    @override
    def _uses_compose(self) -> bool:
        return (self.environment_dir / COMPOSE_FILE_NAME).exists() or bool(
            self.extra_docker_compose_paths
        )

    @property
    def _egress_sidecar(self) -> bool:
        return egress.requires_sidecar(self._requested_policies, compose=self._uses_compose)

    @property
    @override
    def capabilities(self) -> EnvironmentCapabilities:
        # An always-public Compose stack starts without the sidecar, and a VM booted
        # from the task's image has no container to restrict, so neither can later.
        restrictable = self._egress_sidecar or not (
            self._uses_compose or self._native_blocker() is None
        )
        return EnvironmentCapabilities(
            disable_internet=restrictable,
            dynamic_network_policy=restrictable,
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
    def preflight(cls, kwargs: dict[str, Any] | None = None) -> None:
        super().preflight(kwargs)
        if _env_credential() is None:
            raise SystemExit(
                "Luxor requires LUXOR_API_KEY (or LUXOR_AUTH_TOKEN) holding a key that "
                "starts with lx_ or tk_. Create one at https://luxor.ai/docs/account/api-keys."
            )

    @override
    def _validate_definition(self) -> None:
        if self._uses_compose:
            return
        require_agent_environment_definition(
            self.environment_dir,
            docker_image=self.task_env_config.docker_image,
        )

    def _native_blocker(self) -> str | None:
        """Why the task's image can't be the VM itself, or None if it can."""
        if self._runtime is Runtime.DOCKER:
            return "runtime=docker"
        if self._uses_compose:
            return "Docker Compose tasks run several containers"
        if any(p.network_mode != NetworkMode.PUBLIC for p in self._requested_policies):
            return "network_mode no-network and allowlist are enforced around a container"
        if self._custom_vm:
            return "image and snapshot_id choose a VM to run Docker in"
        if self._runtime is Runtime.AUTO and self._uses_reserved_port:
            return "it seems to run an SSH server, and Luxor's own holds port 22 outside Docker"
        return None

    @cached_property
    def _uses_reserved_port(self) -> bool:
        return uses_reserved_port(self.environment_dir)

    # ── Resources ────────────────────────────────────────────────────────

    def _vm_cpus(self) -> int:
        cpus = math.ceil(self._effective_cpus or DEFAULT_CPUS)
        if cpus > VM_MAX_CPUS:
            raise ValueError(f"Task asks for {cpus} CPUs; Luxor VMs have at most {VM_MAX_CPUS}.")
        return max(cpus, 1)

    def _vm_memory_mb(self) -> int:
        memory_mb = self._effective_memory_mb or DEFAULT_MEMORY_MB
        if memory_mb > VM_MAX_MEMORY_MB:
            raise ValueError(
                f"Task asks for {memory_mb} MB of memory; "
                f"Luxor VMs have at most {VM_MAX_MEMORY_MB} MB."
            )
        return max(memory_mb, VM_MIN_MEMORY_MB)

    def _vm_disk_gb(self, *, native: bool = False) -> int:
        storage_mb = self._effective_storage_mb
        task_gb = math.ceil(storage_mb / 1024) if storage_mb else 0
        if self._disk_size_gb_override is not None:
            disk_gb = int(self._disk_size_gb_override)
        elif native:
            disk_gb = (task_gb or NATIVE_DEFAULT_STORAGE_GB) + NATIVE_IMAGE_HEADROOM_GB
        else:
            disk_gb = max(DEFAULT_DISK_GB, task_gb + IMAGE_DISK_HEADROOM_GB)
        if disk_gb > VM_MAX_DISK_GB:
            raise ValueError(
                f"Task needs a {disk_gb} GB disk; Luxor VMs have at most {VM_MAX_DISK_GB} GB."
            )
        return max(disk_gb, VM_MIN_DISK_GB)

    # ── Lifecycle ────────────────────────────────────────────────────────

    @property
    def _sandbox(self) -> AsyncSandbox | None:
        return self._session.sandbox

    @override
    async def start(self, force_build: bool) -> None:
        try:
            await self._start(force_build)
        except SandboxTerminationError:
            # The fallback already spent the cleanup budget. Harbor can retry in stop().
            raise
        except (Exception, asyncio.CancelledError):
            # Not every caller gets as far as stop() after a failed start.
            cleanup = asyncio.create_task(self.stop(delete=True))
            cancelled = await _finish(cleanup)
            cleanup.result()
            if cancelled:
                raise asyncio.CancelledError from None
            raise

    async def _start(self, force_build: bool) -> None:
        budget = self.task_env_config.build_timeout_sec - START_MARGIN_SEC
        self._start_deadline = asyncio.get_running_loop().time() + budget
        if not await self._start_native(force_build):
            try:
                await self._start_docker(force_build)
            except ImagePullError as exc:
                # Luxor may still get the image: it uses the workspace's registry credentials.
                if not self._image_preparing:
                    raise
                self.logger.warning(f"{exc}. Waiting for Luxor to prepare the image instead.")
                await self._discard_sandbox()
                if not await self._start_native(force_build, wait=True):
                    raise

        if self.task_env_config.workdir:
            # cwd="/" because exec would otherwise chdir into the missing workdir.
            await self.exec(
                self._ensure_dirs_command([self.task_env_config.workdir], chmod=False), cwd="/"
            )
        await self.ensure_dirs(self._mount_targets(writable_only=True))
        await self._upload_environment_dir_after_start()

    async def _start_native(self, force_build: bool, *, wait: bool = False) -> bool:
        """Boot the task's image as the VM. False means the task needs Docker instead."""
        prebuilt = should_use_prebuilt_docker_image(
            self.environment_dir,
            docker_image=self.task_env_config.docker_image,
            force_build=force_build,
        )
        blocker = self._native_blocker()
        if not blocker and force_build and not prebuilt:
            blocker = "a forced build of its Dockerfile runs in Docker"
        if blocker:
            if self._runtime is Runtime.NATIVE:
                raise ValueError(f"runtime=native can't run this task: {blocker}.")
            if self._runtime is Runtime.AUTO:
                self.logger.info(f"Running this task in Docker: {blocker}")
            return False
        if self._uses_reserved_port:
            self.logger.warning(
                "This task seems to run an SSH server, but Luxor's own holds port 22 when the "
                "image is the VM. Use --ek runtime=auto to run it in Docker."
            )

        image = self.task_env_config.docker_image if prebuilt else None
        label = image or f"the Dockerfile of {self.environment_name}"
        # A chosen credential means Docker in the VM couldn't pull the image meanwhile.
        wait = wait or self._runtime is Runtime.NATIVE or self._registry_credential is not None
        self._image_preparing = False
        try:
            await self._boot_image(image, label, wait=wait)
            return True
        except ContainerImageNotReadyError as exc:
            self._image_preparing = True
            self.logger.debug(f"{label} is prepared by template build {exc.build_id}")
            self.logger.info(
                f"Luxor is preparing {label} to boot directly; running this trial in Docker "
                "meanwhile. Pass --ek runtime=native to wait for it instead."
            )
        except (SandboxError, NativeUnsupportedError, TimeoutError) as exc:
            message = _boot_failure(label, exc)
            if not _docker_can_run(exc):
                if isinstance(exc, TemplateBuildFailedError):
                    raise SandboxBuildFailedError(message) from exc
                raise
            if self._runtime is Runtime.NATIVE:
                raise SandboxBuildFailedError(
                    f"{message}\nPass --ek runtime=auto to run it in Docker instead."
                ) from exc
            await self._discard_sandbox()
            # A workspace limit is the same for every trial of a job; warn about it once.
            level = logging.INFO if str(exc) in _reported_fallbacks else logging.WARNING
            _reported_fallbacks.add(str(exc))
            self.logger.log(level, f"{message}. Running it in Docker")
        return False

    async def _boot_image(self, image: str | None, label: str, *, wait: bool) -> None:
        """Boot *image*, or the template of the task's Dockerfile."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        while True:
            try:
                if image:
                    await self._create_sandbox(container_image=image)
                else:
                    await self._create_from_dockerfile()
                break
            except ContainerImageNotReadyError as exc:
                if not wait:
                    raise
                await self._wait_for_image(label, exc.build_id)
        native = NativeContainer(
            self._require_sandbox(), self._host_exec, transfer_timeout_sec=TRANSFER_TIMEOUT_SEC
        )
        await native.start(self._merge_env(None))
        self._native = native
        self.logger.info(f"Booted {label} directly in {loop.time() - started:.1f}s")

    async def _create_from_dockerfile(self) -> None:
        size = (self._vm_cpus(), self._vm_memory_mb(), self._vm_disk_gb(native=True))
        name = template_name(self.environment_name, self.environment_dir, size)
        try:
            await self._create_sandbox(template=name)
        except RegistryImageNotFoundError:
            try:
                async with AsyncClient(**self._endpoint_kwargs()) as client:
                    await start_build(client, name, self.environment_dir, size)
            except (ContainerImageNotReadyError, TemplateBuildFailedError, QuotaExceededError):
                raise
            except SandboxError as exc:  # Docker in the VM doesn't need templates.
                raise NativeUnsupportedError(f"starting its build failed: {exc}") from exc
            await self._create_sandbox(template=name)

    async def _wait_for_image(self, label: str, build_id: str) -> None:
        self.logger.info(f"Waiting for Luxor to prepare {label}; later trials reuse it")
        timeout_sec = max(self._start_deadline - asyncio.get_running_loop().time(), 0)
        async with AsyncClient(**self._endpoint_kwargs()) as client:
            try:
                await client.templates.wait_build(build_id, timeout=timeout_sec)
            except TimeoutError:
                raise TimeoutError(
                    f"Luxor is still preparing {label} and build_timeout_sec="
                    f"{self.task_env_config.build_timeout_sec:g} is nearly over. It keeps going, "
                    "so a later trial can use the image; runtime=auto uses Docker meanwhile."
                ) from None

    async def _start_docker(self, force_build: bool) -> None:
        await self._create_sandbox()
        result = await self._host_shell(
            f'd="$HOME/{HARBOR_DIR_NAME}" && mkdir -p "$d/xfer" "$d/build" && printf %s "$d"',
            timeout_sec=30,
            privileged=False,
            check=True,
        )
        harbor_dir = (result.stdout or "").strip()
        if not harbor_dir.startswith("/") or "\n" in harbor_dir:
            raise RuntimeError(f"Luxor VM reported an invalid work directory: {result.stdout!r}")
        self._harbor_dir = harbor_dir
        await self._host_shell(DOCKER_BOOTSTRAP, timeout_sec=BOOTSTRAP_TIMEOUT_SEC, check=True)
        if self._egress_sidecar:
            await self._prepare_egress_sidecar()

        if self._compose is not None:
            await self._compose.start(force_build)
            return
        docker_image = self.task_env_config.docker_image
        if docker_image and should_use_prebuilt_docker_image(
            self.environment_dir, docker_image=docker_image, force_build=force_build
        ):
            await self._pull_image(docker_image)
            image = docker_image
        else:
            image = await self._build_image()
        await self._run_container(image)

    @override
    async def stop(self, delete: bool) -> None:
        session_id = self._session.id
        if not session_id:
            return
        if not delete:
            self.logger.warning(
                f"Leaving Luxor session {session_id} running because delete=False; "
                f"it terminates after max_duration_sec={self._max_duration_sec}."
            )
            return
        try:
            await self._discard_sandbox()
        except SandboxTerminationError as exc:
            self.logger.warning(str(exc))

    async def _discard_sandbox(self) -> None:
        # Don't start a replacement if the first VM might still be running.
        await self._session.close()
        self._native = None

    def _endpoint_kwargs(self) -> dict[str, str]:
        return {"base_url": self._base_url} if self._base_url else {}

    async def _create_sandbox(
        self, *, container_image: str | None = None, template: str | None = None
    ) -> None:
        native = container_image is not None or template is not None
        create_kwargs: dict[str, Any] = {
            "name": _session_name(self.session_id),
            "cpu_cores": self._vm_cpus(),
            "memory_mb": self._vm_memory_mb(),
            "disk_size_gb": self._vm_disk_gb(native=native),
            "max_duration": self._max_duration_sec,
            "metadata": {
                "harbor_session_id": self.session_id,
                "harbor_environment": self.environment_name,
                "harbor_runtime": Runtime.NATIVE if native else Runtime.DOCKER,
            },
            "tags": ["harbor"],
            **self._endpoint_kwargs(),
        }
        if container_image:
            # fail_if_not_ready keeps the create short; _wait_for_image does the waiting.
            create_kwargs["container_image"] = CreateContainerImage(
                container_image, credential=self._registry_credential, fail_if_not_ready=True
            )
        elif template:
            create_kwargs["image"] = template
        elif self._luxor_image:
            create_kwargs["image"] = self._luxor_image
        elif self._snapshot_id:
            create_kwargs["snapshot_id"] = self._snapshot_id

        sandbox = await self._create_when_there_is_room(create_kwargs)
        self.logger.debug(f"Created Luxor session {sandbox.id}")
        if not native:
            await sandbox.wait_ready(timeout=READY_TIMEOUT_SEC)
            return
        limit = NATIVE_READY_TIMEOUT_SEC if self._runtime is Runtime.AUTO else READY_TIMEOUT_SEC
        # Preparing the image may have used most of Harbor's start timeout.
        remaining = self._start_deadline - asyncio.get_running_loop().time()
        try:
            await sandbox.wait_ready(timeout=max(min(limit, remaining), 1))
        except (SandboxError, TimeoutError) as exc:
            raise NativeUnsupportedError(f"the VM did not become ready: {exc}") from exc

    async def _create_when_there_is_room(self, create_kwargs: dict[str, Any]) -> AsyncSandbox:
        """Create the sandbox, waiting out a full workspace like other Harbor providers."""
        loop = asyncio.get_running_loop()
        for attempt in itertools.count(1):
            try:
                return await self._session.create(**create_kwargs)
            except SandboxError as exc:
                # Jittered, so waiting trials don't retry in lockstep.
                delay = random.uniform(1, min(2**attempt, MAX_CREATE_RETRY_WAIT_SEC))
                if not _frees_up(exc) or loop.time() + delay >= self._start_deadline:
                    raise
                if attempt == 1:
                    self.logger.info(f"Waiting for room to start a Luxor VM: {exc}")
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def _pull_image(self, image: str) -> None:
        result = await self._host_exec(
            ["docker", "pull", "-q", image],
            timeout_sec=round(self.task_env_config.build_timeout_sec),
        )
        if result.return_code != 0:
            raise ImagePullError(f"docker pull {image} failed: {_tail(result).strip()}")

    async def _build_image(self) -> str:
        tag = _image_tag(self.environment_name)
        staged = await self._stage_dir_archive(self.environment_dir)
        build_dir = shlex.quote(self._build_dir)
        await self._host_shell(
            f"rm -rf {build_dir} && mkdir -p {build_dir} "
            f"&& tar -xf {shlex.quote(staged)} -C {build_dir} && rm -f {shlex.quote(staged)}",
            timeout_sec=TRANSFER_TIMEOUT_SEC,
            check=True,
        )
        result = await self._host_exec(
            ["docker", "build", "-t", tag, self._build_dir],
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
    # Allowlists, and any restricted policy in a Compose task, run Harbor's
    # egress-control sidecar (see egress.py); task containers share its network
    # namespace.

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
        if self._native is not None:
            return await self._native.exec(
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

    @override
    async def attach(self) -> None:
        sandbox = self._require_sandbox()
        if shutil.which("luxor") is None:
            raise RuntimeError(
                "Attaching needs the luxor CLI: https://luxor.ai/docs/sandbox/cli. "
                f"The session is {sandbox.id}."
            )
        if self._native is not None:
            workdir = self.task_env_config.workdir or self._native.workdir
            command = f"cd {shlex.quote(workdir)}; exec bash"
        else:
            container = CONTAINER
            if self._compose is not None:
                container = (
                    "$(sudo docker ps -qf label=com.docker.compose.project="
                    f"{COMPOSE_PROJECT_NAME} -f label=com.docker.compose.service="
                    f"{MAIN_SERVICE_NAME})"
                )
            workdir = self.task_env_config.workdir
            flags = f"-it -w {shlex.quote(workdir)}" if workdir else "-it"
            command = f"exec sudo docker exec {flags} {container} bash"
        # Printed, since Harbor doesn't show log messages here.
        print(
            f"Attaching to Luxor session {sandbox.id}. It keeps running after you leave; "
            f"end it with: luxor sandbox terminate {sandbox.id}",
            flush=True,
        )
        os.execvp("luxor", ["luxor", "sandbox", "ssh", sandbox.id, "--", "-t", command])

    def _require_sandbox(self) -> AsyncSandbox:
        if self._sandbox is None:
            raise RuntimeError("Luxor session not started. Call start() first.")
        return self._sandbox

    def _vm_dir(self, name: str) -> str:
        if self._harbor_dir is None:
            raise RuntimeError("Luxor session not started. Call start() first.")
        return f"{self._harbor_dir}/{name}"

    @property
    def _xfer_dir(self) -> str:
        return self._vm_dir("xfer")

    @property
    def _build_dir(self) -> str:
        return self._vm_dir("build")

    @property
    def _compose_dir(self) -> str:
        return self._vm_dir("compose")

    @property
    def _compose_project_dir(self) -> str:
        return self._vm_dir("environment")

    async def _host_exec(
        self,
        argv: list[str],
        *,
        timeout_sec: int | None = None,
        privileged: bool = True,
        env: dict[str, str] | None = None,
        **options: Any,
    ) -> ExecResult:
        """Run argv on the VM itself (root by default, for Docker access)."""
        sandbox = self._require_sandbox()
        # Luxor applies a 30s default when no timeout is passed; Harbor's None means unbounded.
        budget = timeout_sec or self._max_duration_sec
        try:
            result = await sandbox.exec(
                *argv, timeout=budget, privileged=privileged, env=env, **options
            )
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
    # Luxor's file API only reaches the VM user's home, so every transfer is two hops:
    # local <-> _xfer_dir on the VM (Luxor fs), then _xfer_dir <-> container (docker cp).

    def _staging_path(self, suffix: str = "") -> str:
        return f"{self._xfer_dir}/{uuid4().hex}{suffix}"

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
        if self._native is not None:
            await self._native.upload_file(source_path, target_path)
            return
        staged = self._staging_path()
        await self._require_sandbox().fs.upload(source_path, staged)
        parent = posixpath.dirname(target_path) or "/"
        await self._host_shell(
            f"chmod {_file_mode(source_path)} {shlex.quote(staged)} "
            f"&& docker exec {CONTAINER} mkdir -p {shlex.quote(parent)} "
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
        if self._native is not None:
            await self._native.upload_dir(source_dir, target_dir)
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
        if self._native is not None:
            await self._native.download_file(source_path, target_path)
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
        if self._native is not None:
            await self._native.download_dir(source_dir, target_dir)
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
    overrides in _compose_dir, the task's environment/ in _compose_project_dir,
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
        # Harbor passes every policy a trial will switch to, so a stack that is
        # always public runs without the egress-control sidecar.
        self._egress = env._egress_sidecar
        self._egress_services: dict[str, Any] = {}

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
            self._env._compose_project_dir,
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
            f"chmod {_file_mode(source_path)} {shlex.quote(staged)} "
            f"&& mkdir -p {shlex.quote(parent)} "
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
            f"{self._env._compose_dir}/{RESOURCES_COMPOSE_NAME}",
            f"{self._env._compose_dir}/{template.name}",
            f"{self._env._compose_dir}/{MOUNTS_COMPOSE_NAME}",
        ]
        if (self._env.environment_dir / COMPOSE_FILE_NAME).exists():
            files.append(f"{self._env._compose_project_dir}/{COMPOSE_FILE_NAME}")
        files += [f"{self._env._compose_dir}/{name}" for name in self._extra_compose_names()]
        files.append(f"{self._env._compose_dir}/{ENV_COMPOSE_NAME}")
        if self._egress:
            files.append(f"{self._env._compose_dir}/{COMPOSE_EGRESS_CONTROL_PATH.name}")
            if self._egress_services:
                files.append(f"{self._env._compose_dir}/{egress.SERVICES_COMPOSE_NAME}")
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
            context_dir=env._compose_project_dir,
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
            for template in (COMPOSE_BUILD_PATH, COMPOSE_PREBUILT_PATH):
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
                        json.dumps({"services": self._egress_services}, indent=2)
                    )
            await self._stage_dir_to_host(root, env._compose_dir)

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
            self._egress_services = egress.service_overrides(self._user_compose_paths())
        volumes = self._volumes()
        self._compose_env = self._compose_env_vars(volumes)
        await self._stage_compose_files(volumes)
        await self._stage_dir_to_host(env.environment_dir, env._compose_project_dir)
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
        result = await self._compose_exec(
            ["exec", "-T", egress.SIDECAR_CONTAINER, *egress.policy_command(network_policy)],
            timeout_sec=60,
        )
        if result.return_code != 0:
            raise RuntimeError(f"Failed to apply network policy: {_tail(result)}")


def _file_mode(path: Path | str) -> str:
    """The permission bits, which Luxor's file API doesn't carry over."""
    return f"{Path(path).stat().st_mode & 0o777:o}"


def _tail(result: ExecResult, limit: int = 2000) -> str:
    output = "\n".join(part for part in (result.stdout, result.stderr) if part)
    return output[-limit:] or f"exit code {result.return_code}"

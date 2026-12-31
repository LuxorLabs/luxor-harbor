"""Network allowlists through Harbor's egress-control sidecar.

Harbor's local Docker environment enforces ``allowlist`` (and switches
policies between phases) with a sidecar container that owns the network
namespace: gost as a transparent proxy that matches SNI/Host and IPs against
the allowlist, and nftables that redirects or rejects everything else. The task
containers join that namespace and get no ``NET_ADMIN`` of their own.

This module runs the same sidecar in the Luxor VM, with plain ``docker`` for
single-container tasks and as a Compose service for Compose tasks. It only
builds commands, scripts and Compose overrides; the caller runs them on the VM.
"""

from __future__ import annotations

import base64
import hashlib
import io
import shlex
import tarfile
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from harbor.constants import MAIN_SERVICE_NAME
from harbor.environments.docker import EGRESS_CONTROL_SIDECAR_CONTEXT_PATH
from harbor.models.task.config import (
    NetworkAllowlistEntryType,
    NetworkMode,
    NetworkPolicy,
    classify_network_allowlist_entry,
    normalize_allowed_hosts,
)

# Also the Compose service name, as in Harbor's docker-compose-egress-control.yaml.
SIDECAR_CONTAINER = "harbor-docker-egress-control-sidecar"
SIDECAR_IMAGE_REPO = "harbor-egress-control-sidecar"
# Must match harbor's entrypoint.sh and docker-compose-egress-control.yaml.
SIDECAR_ENTRYPOINT = "/opt/egress-sidecar/entrypoint.sh"
SIDECAR_READY_FILE = "/tmp/harbor-docker-egress-control-sidecar.ready"
SIDECAR_READY_TIMEOUT_SEC = 60
SIDECAR_READY_POLL_SEC = 0.5
SIDECAR_READY_CHECK_TIMEOUT_SEC = 10
SERVICES_COMPOSE_NAME = "docker-compose-egress-control-services.json"

_IPV6_ENTRY_TYPES = (NetworkAllowlistEntryType.IPV6_ADDRESS, NetworkAllowlistEntryType.IPV6_CIDR)


def requires_sidecar(policies: Iterable[NetworkPolicy], *, compose: bool) -> bool:
    """Whether any of *policies* needs the sidecar.

    Compose stacks need it for any restricted policy, as in Harbor's Docker
    environment, so services besides ``main`` are restricted too. A single
    container only needs it for allowlists; no-network takes it off the bridge.
    """
    restricted = (
        (NetworkMode.ALLOWLIST, NetworkMode.NO_NETWORK) if compose else (NetworkMode.ALLOWLIST,)
    )
    return any(policy.network_mode in restricted for policy in policies)


def allowlist_capabilities(enabled: bool) -> dict[str, bool]:
    # Luxor VMs have no IPv6 egress, so IPv6 entries are rejected before start.
    return {
        "network_allowlist": enabled,
        "network_allowlist_hostnames": enabled,
        "network_allowlist_wildcard_hostnames": enabled,
        "network_allowlist_ipv4_addresses": enabled,
        "network_allowlist_ipv4_cidrs": enabled,
    }


def allowed_hosts(policy: NetworkPolicy) -> list[str]:
    """The policy's entries, checked again with Harbor's own validator.

    Harbor validates entries from task.toml and the CLI, but ``NetworkPolicy``
    itself accepts any string, and the sidecar splits its initial list on
    whitespace.
    """
    hosts = []
    for entry in policy.allowed_hosts:
        try:
            (host,) = normalize_allowed_hosts([entry])
        except ValueError as exc:
            raise ValueError(f"Invalid allowed_hosts entry {entry!r}: {exc}") from None
        if classify_network_allowlist_entry(host) in _IPV6_ENTRY_TYPES:
            raise ValueError(f"allowed_hosts entry {entry!r} is IPv6; Luxor VMs have no IPv6.")
        hosts.append(host)
    return hosts


def _context_files(context: Path) -> list[Path]:
    return sorted(p for p in context.rglob("*") if p.is_file())


@cache
def sidecar_image(context: Path = EGRESS_CONTROL_SIDECAR_CONTEXT_PATH) -> str:
    """Content-addressed tag, so a snapshot's prebuilt image is reused only if unchanged."""
    digest = hashlib.sha256()
    for path in _context_files(context):
        digest.update(path.relative_to(context).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return f"{SIDECAR_IMAGE_REPO}:{digest.hexdigest()[:16]}"


@cache
def _context_archive_b64(context: Path = EGRESS_CONTROL_SIDECAR_CONTEXT_PATH) -> str:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path in _context_files(context):
            info = tar.gettarinfo(str(path), arcname=path.relative_to(context).as_posix())
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            with path.open("rb") as fileobj:
                tar.addfile(info, fileobj)
    return base64.b64encode(buffer.getvalue()).decode()


def ensure_image_script() -> str:
    """Build the sidecar image in the VM unless it is already there (e.g. from a snapshot).

    The build context is a few KB, so it travels inline instead of through the
    file API.
    """
    # Runs as root, also in `prepare`: keep it out of the VM user's home, which trials write to.
    image = shlex.quote(sidecar_image())
    return (
        f"docker image inspect {image} >/dev/null 2>&1 && exit 0\n"
        "set -e\n"
        "build_dir=$(mktemp -d)\n"
        "trap 'rm -rf \"$build_dir\"' EXIT\n"
        f'echo {_context_archive_b64()} | base64 -d | tar -xz -C "$build_dir"\n'
        f'docker build -q -t {image} "$build_dir" >/dev/null\n'
    )


def kernel_probe_argv() -> list[str]:
    """Load the sidecar's own nftables ruleset in a throwaway network namespace.

    A sidecar that starts in ``allowlist`` or ``no-network`` proves this by
    becoming ready; one that starts ``public`` loads no rules until a later
    phase, so the probe catches a kernel that cannot enforce them up front.
    """
    return [
        "docker", "run", "--rm", "--network", "none", "--cap-add", "NET_ADMIN",
        "--entrypoint", "network-policy", sidecar_image(), "deny-all",
    ]  # fmt: skip


def initial_env(policy: NetworkPolicy) -> dict[str, str]:
    return {
        "EGRESS_CONTROL_INITIAL_NETWORK_MODE": policy.network_mode.value,
        "EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS": " ".join(allowed_hosts(policy)),
    }


def run_sidecar_argv(policy: NetworkPolicy, *, name: str = SIDECAR_CONTAINER) -> list[str]:
    """``docker run`` for the sidecar, starting in the given policy."""
    env_args = [
        arg for key, value in initial_env(policy).items() for arg in ("-e", f"{key}={value}")
    ]
    return [
        "docker", "run", "-d", "--name", name,
        "--init",
        "--cap-add", "NET_ADMIN",
        "--cap-add", "NET_RAW",
        *env_args,
        "--entrypoint", SIDECAR_ENTRYPOINT,
        sidecar_image(),
    ]  # fmt: skip


def network_args(*, name: str = SIDECAR_CONTAINER) -> list[str]:
    """``docker run`` flags that put a task container behind the sidecar."""
    return ["--network", f"container:{name}", "--cap-drop", "NET_RAW"]


def ready_check_script(*, name: str = SIDECAR_CONTAINER) -> str:
    """Exit 0 once the sidecar applied its initial policy, 2 if it stopped, 1 otherwise."""
    quoted = shlex.quote(name)
    return (
        f"docker exec {quoted} test -f {SIDECAR_READY_FILE} && exit 0\n"
        f"[ \"$(docker inspect -f '{{{{.State.Running}}}}' {quoted} 2>/dev/null)\" = true ]"
        " || exit 2\n"
        "exit 1\n"
    )


def logs_argv(*, name: str = SIDECAR_CONTAINER) -> list[str]:
    return ["docker", "logs", "--tail", "50", name]


def policy_command(policy: NetworkPolicy) -> list[str]:
    """The ``network-policy`` command that switches the sidecar to *policy*."""
    match policy.network_mode:
        case NetworkMode.PUBLIC:
            return ["network-policy", "allow-all"]
        case NetworkMode.ALLOWLIST if policy.allowed_hosts:
            return ["network-policy", "allow", *allowed_hosts(policy)]
        case NetworkMode.NO_NETWORK | NetworkMode.ALLOWLIST:
            # Harbor 0.32's gost can keep the previous list when it reloads an empty
            # file. Loopback is already local, and makes the replacement nonempty.
            return ["network-policy", "allow", "127.0.0.1/32"]
    raise ValueError(f"Invalid network mode: {policy.network_mode}")


def apply_policy_argv(policy: NetworkPolicy, *, name: str = SIDECAR_CONTAINER) -> list[str]:
    return ["docker", "exec", name, *policy_command(policy)]


# ── Compose ─────────────────────────────────────────────────────────────


def service_overrides(compose_paths: Iterable[Path]) -> dict[str, Any]:
    """Services to route through the sidecar, chosen as Harbor's Docker environment does.

    That is ``main`` and every service in the task's Compose files that
    declares neither ``network_mode`` nor ``networks``; services with their own
    networking keep it.
    """
    explicit: dict[str, bool] = {}
    for path in compose_paths:
        document = yaml.safe_load(Path(path).read_text())
        services = document.get("services") if isinstance(document, dict) else None
        if not isinstance(services, dict):
            continue
        for name, config in services.items():
            if not isinstance(name, str):
                continue
            declares = isinstance(config, dict) and (
                "network_mode" in config or "networks" in config
            )
            explicit[name] = explicit.get(name, False) or declares
    explicit.setdefault(MAIN_SERVICE_NAME, False)
    explicit.pop(SIDECAR_CONTAINER, None)
    services: dict[str, Any] = {
        name: {
            "network_mode": f"service:{SIDECAR_CONTAINER}",
            "depends_on": {SIDECAR_CONTAINER: {"condition": "service_healthy"}},
            # Only the sidecar should be able to mark its traffic as exempt.
            "cap_drop": ["NET_RAW"],
        }
        for name, declares in explicit.items()
        if not declares
    }
    # Services that keep their own networking still need to resolve by name.
    internal = [name for name, declares in explicit.items() if declares]
    if services and internal:
        services[SIDECAR_CONTAINER] = {
            "environment": {"EGRESS_CONTROL_INTERNAL_HOSTS": " ".join(internal)}
        }
    return services

"""Prepare, inspect and clean up the Luxor sessions Harbor runs on."""

from __future__ import annotations

import argparse
import asyncio

from luxor_ai import AsyncClient, SandboxError

from luxor_harbor import egress
from luxor_harbor.dockerfile import TEMPLATE_PREFIX, TEMPLATE_TAG
from luxor_harbor.environment import (
    DOCKER_BOOTSTRAP,
    SNAPSHOT_ENV_VAR,
    CreateOutcomeUnknownError,
    SandboxSession,
)

HARBOR_TAG = "harbor"
# Restores can grow a snapshot's CPU, memory and disk but not shrink them, so
# keep the base small; a trial that asks for less than this gets the base size.
BASE_CPUS = 1
BASE_MEMORY_MB = 1024
BASE_DISK_GB = 20
ACTIVE_STATES = {"CREATING", "RUNNING", "PAUSING", "PAUSED", "RESUMING"}


async def _active_sessions(client: AsyncClient):
    sessions = await client.list(tags=[HARBOR_TAG])
    return [s for s in sessions if s.info.state in ACTIVE_STATES]


async def _list() -> int:
    client = AsyncClient()
    sessions = await _active_sessions(client)
    for session in sessions:
        info = session.info
        print(
            f"{info.id}  {info.state:<9} {info.cpu_cores} vCPU {info.memory_mb} MB  "
            f"{info.metadata.get('harbor_runtime', '-'):<6} "
            f"{info.metadata.get('harbor_session_id', info.name)}"
        )
    print(f"{len(sessions)} active Harbor session(s)")
    return 0


async def _cleanup() -> int:
    client = AsyncClient()
    sessions = await _active_sessions(client)
    failed = 0
    for session in sessions:
        try:
            await session.close()
            print(f"terminated {session.info.id}")
        except Exception as exc:
            failed += 1
            print(f"failed to terminate {session.info.id}: {exc}")
    print(f"terminated {len(sessions) - failed} of {len(sessions)} Harbor session(s)")
    return 1 if failed else 0


async def _cleanup_images() -> int:
    client = AsyncClient()
    templates = await client.templates.list(tags=[TEMPLATE_TAG])
    ours = [t for t in templates if t.name.startswith(TEMPLATE_PREFIX)]
    failed = 0
    for template in ours:
        try:
            await client.templates.delete(template.id)
            print(f"deleted {template.name}")
        except Exception as exc:
            failed += 1
            print(f"failed to delete {template.name}: {exc}")
    print(f"deleted {len(ours) - failed} of {len(ours)} Dockerfile image(s)")
    return 1 if failed else 0


async def _prepare(name: str) -> int:
    # Tagged like trial VMs so `sessions` and `cleanup` also see a leaked prepare VM.
    session = SandboxSession()
    try:
        sandbox = await session.create(
            name=name,
            cpu_cores=BASE_CPUS,
            memory_mb=BASE_MEMORY_MB,
            disk_size_gb=BASE_DISK_GB,
            max_duration=1800,
            tags=[HARBOR_TAG],
        )
        await sandbox.wait_ready(timeout=300)
        result = await sandbox.exec("bash", "-c", DOCKER_BOOTSTRAP, timeout=900, privileged=True)
        if result.exit_code != 0 or result.timed_out:
            print(f"Docker install failed:\n{result.stdout_text}{result.stderr_text}")
            return 1
        result = await sandbox.exec(
            "bash", "-c", egress.ensure_image_script(), timeout=600, privileged=True
        )
        if result.exit_code != 0 or result.timed_out:
            print(f"Building the egress sidecar failed:\n{result.stdout_text}{result.stderr_text}")
            return 1
        snapshot = await sandbox.snapshot(name=name)
        # Wait until the snapshot restores on any host, not just the one it was taken on.
        snapshot = await AsyncClient().snapshots.wait_durable(snapshot.id, timeout=900)
    except (SandboxError, TimeoutError, CreateOutcomeUnknownError) as exc:
        print(f"Preparing the snapshot failed: {exc}")
        return 1
    finally:
        await session.close()
    print(f"Snapshot {snapshot.id} is ready. Use it with:\n")
    print(f"  export {SNAPSHOT_ENV_VAR}={snapshot.id}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare",
        help="Build a Luxor snapshot with Docker, Docker Compose and the egress sidecar, "
        "for faster trial startup.",
    )
    prepare.add_argument("--name", default="harbor-docker-base")
    commands.add_parser("sessions", help="List active Luxor sessions started by Harbor.")
    cleanup = commands.add_parser(
        "cleanup", help="Terminate every active Luxor session started by Harbor."
    )
    cleanup.add_argument(
        "--images",
        action="store_true",
        help="Delete the images built from tasks' Dockerfiles instead.",
    )
    args = parser.parse_args()
    if args.command == "prepare":
        raise SystemExit(asyncio.run(_prepare(args.name)))
    if args.command == "cleanup" and args.images:
        raise SystemExit(asyncio.run(_cleanup_images()))
    handler = {"sessions": _list, "cleanup": _cleanup}[args.command]
    raise SystemExit(asyncio.run(handler()))

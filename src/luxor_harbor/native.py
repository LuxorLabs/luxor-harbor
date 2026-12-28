"""Runs a task's container image as the Luxor VM itself, without Docker.

Luxor boots the image's filesystem with its own init, so there is no container
to ``docker exec`` into. This module makes that VM behave like the container
``docker run IMAGE sh -c "sleep infinity"`` would have been: same working
directory, users, exit codes and entrypoint.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import posixpath
import re
import shlex
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from harbor.environments.base import ExecResult
from harbor.environments.tar_transfer import extract_dir_from_file, pack_dir_to_file
from luxor_ai import SandboxError, SessionTerminatedError

if TYPE_CHECKING:
    from luxor_ai import AsyncSandbox

logger = logging.getLogger(__name__)

# Written by Luxor's image converter: the image's workdir, env, entrypoint and cmd.
IMAGE_RUNTIME_PATH = "/etc/luxor/image-runtime.json"
SIGKILL_EXIT_CODE = 137
GUEST_RESTART_TIMEOUT_SEC = 15
TRANSFER_CHUNK_BYTES = 1 << 20
CLEANUP_TIMEOUT_SEC = 10
# Account names Luxor's exec accepts.
_ACCOUNT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9._-]{0,31}")
_CHANGED_WHILE_READ = ("file changed as we read it", "File removed before we read it")

# Luxor's guest agent listens on ports 22 (SSH) and 7681 (web terminal) of a VM booted
# from an image, so a task can't run its own server there. One whose outcome depends on
# those ports has to mention them to the agent, the verifier or the image build.
# A wrong match only costs the faster start; a missed one can change the task's result.
_LOCAL = rb"(?:localhost|127\.0\.0\.1|0\.0\.0\.0)"
_RESERVED_PORT_USE = re.compile(
    rb"\bsshd\b|openssh-server|\bdropbear\b|\bservice ssh\b|\bssh server\b"
    rb"|ssh://\S*?" + _LOCAL + rb"\b"
    rb"|(?:\bports?|\s-p)[ =:]*(?:22|7681)\b|" + _LOCAL + rb":(?:22|7681)\b"
    rb"|\bttyd\b|(?:\bon|" + _LOCAL + rb") 7681\b"
    rb"|\bEXPOSE\b[^\n]*\b(?:22|7681)\b"
    # git@localhost:/repo, but not the user in postgres://me:pw@localhost:5432.
    rb"|(?<![\w.:/-])[\w.-]+@" + _LOCAL + rb"\b(?!:\d)",
    re.IGNORECASE,
)
_SCANNED_FILE_MAX_BYTES = 1 << 20

# $1 cwd, $2 unique id, $3 command.
#
# Luxor's exec returns once stdout and stderr reach EOF, so a background process
# that inherits them (`server &`) would hold the call open. The command writes to
# pipes instead: when it exits while something still holds them, `cat` hands the
# pipes over to a drain, so the process keeps running and never gets a SIGPIPE.
# TERM is caught because `pkill -f` patterns also match this script's arguments.
EXEC_SCRIPT = r"""
cd -- "$1" || exit 127
exec 8>&2 2>/dev/null
trap : TERM
for d in /dev/shm /tmp; do
  o=$d/.harbor-$2.o e=$d/.harbor-$2.e
  mkfifo -m 600 "$o" "$e" && break
  rm -f "$o" "$e"
  d=
done
[ -n "$d" ] || exec bash -c "$3" 2>&8 8>&-
exec 9<>"$o" 5<"$o" 6>"$o" 9>&- 9<>"$e" 3<"$e" 4>"$e" 9>&-
rm -f "$o" "$e"
cat <&5 3<&- 4>&- 6>&- 8>&- & a=$!
cat <&3 >&8 4>&- 5<&- 6>&- 8>&- & b=$!
bash -c "$3" >&6 2>&4 3<&- 4>&- 5<&- 6>&- 8>&-
rc=$?
exec 4>&- 6>&-
{ sleep 1; cat <&5 & cat <&3 & kill "$a" "$b"; } >/dev/null 8>&- & w=$!
wait "$a"; wait "$b"
kill "$w"
exit "$rc"
"""

# Docker hosts and Kubernetes nodes run with overcommit enabled; tasks that
# reserve large virtual allocations up front (e.g. a big malloc) fail without it.
PROBE_SCRIPT = f"""
echo 1 2>/dev/null >/proc/sys/vm/overcommit_memory
echo "$PPID"
command -v tar || echo
pwd
cat {IMAGE_RUNTIME_PATH} 2>/dev/null || true
"""

# $1 cwd, then the entrypoint and its arguments.
ENTRYPOINT_SCRIPT = '{ cd -- "$1" && shift && exec "$@"; } >/dev/null 2>&1 </dev/null &'
# What Harbor's Docker environments pass the entrypoint, to keep the container up.
KEEPALIVE = ["sh", "-c", "sleep infinity"]


class NativeUnsupportedError(RuntimeError):
    """The image booted, but Harbor can't run a task in it without Docker."""


class UnknownUserError(ValueError):
    pass


def uses_reserved_port(environment_dir: Path) -> bool:
    """Whether the task looks like it runs a server on a port Luxor's agent holds."""
    task_dir = environment_dir.parent
    files = list(environment_dir.rglob("*"))
    if (task_dir / "task.toml").exists():
        files += [task_dir / "instruction.md"]
        for name in ("tests", "steps", "solution"):
            files += (task_dir / name).rglob("*")
    return any(
        path.is_file()
        and path.stat().st_size <= _SCANNED_FILE_MAX_BYTES
        and _RESERVED_PORT_USE.search(path.read_bytes())
        for path in files
    )


@dataclass(frozen=True)
class GuestAccount:
    name: str
    # A line to append to /etc/passwd first, when no account fits.
    passwd_entry: str | None = None


def resolve_account(user: str, passwd: str, group: str) -> GuestAccount:
    """The guest account for a Docker-style ``user[:group]``, by name or id.

    Luxor only runs commands as a named account, while Docker accepts ids that
    /etc/passwd doesn't list; those get an entry with Docker's defaults (group 0
    and home ``/``).
    """
    accounts = [f for line in passwd.splitlines() if len(f := line.split(":")) >= 7]
    owner, _, owner_group = user.partition(":")
    # str.isdecimal() alone also accepts digits of other scripts.
    owner_is_id = owner.isascii() and owner.isdecimal()
    account = next((f for f in accounts if f[0] == owner), None) or next(
        (f for f in accounts if owner_is_id and f[2] == owner), None
    )
    if account is None and not owner_is_id:
        raise UnknownUserError(f"unable to find user {owner}: no matching entries in /etc/passwd")
    uid, gid, home = (account[2], account[3], account[5]) if account else (owner, "0", "/")
    if owner_group:
        groups = [f for line in group.splitlines() if len(f := line.split(":")) >= 3]
        listed = next((f[2] for f in groups if f[0] == owner_group), None)
        if listed is None and not (owner_group.isascii() and owner_group.isdecimal()):
            raise UnknownUserError(
                f"unable to find group {owner_group}: no matching entries in /etc/group"
            )
        gid = listed or owner_group
    if account and account[3] == gid and _ACCOUNT_NAME.fullmatch(account[0]):
        return GuestAccount(account[0])
    alias = f"harbor-{uid}-{gid}"
    if any(f[0] == alias for f in accounts):
        return GuestAccount(alias)
    entry = f"{alias}:x:{uid}:{gid}::{home or '/'}:/bin/sh\n"
    return GuestAccount(alias, entry if not passwd or passwd.endswith("\n") else f"\n{entry}")


def _packed(result: ExecResult) -> bool:
    """Whether tar wrote a usable archive; GNU tar exits 1 if a file changed meanwhile."""
    if result.return_code == 0:
        return True
    lines = [line for line in (result.stderr or "").splitlines() if line.strip()]
    return (
        result.return_code == 1
        and bool(lines)
        and all(any(text in line for text in _CHANGED_WHILE_READ) for line in lines)
    )


async def _read_chunks(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as source:
        while chunk := await asyncio.to_thread(source.read, TRANSFER_CHUNK_BYTES):
            yield chunk


class NativeContainer:
    """Harbor's exec and file operations on a VM booted from the task's image."""

    def __init__(
        self,
        sandbox: AsyncSandbox,
        run: Callable[..., Awaitable[ExecResult]],
        *,
        transfer_timeout_sec: int,
    ):
        self._sandbox = sandbox
        # LuxorEnvironment._host_exec: argv, timeout_sec, privileged, env, user, cwd.
        self._run = run
        self._transfer_timeout_sec = transfer_timeout_sec
        self._guest_pid = ""
        self._accounts: dict[str, str] = {}
        self._accounts_lock = asyncio.Lock()
        self.workdir = "/"
        self.entrypoint: list[str] = []

    # ── Start ────────────────────────────────────────────────────────────

    async def start(self, env: dict[str, str] | None) -> None:
        probe = await self._shell(PROBE_SCRIPT, timeout_sec=30, cwd=None)
        lines = (probe.stdout or "").split("\n", 3)
        if probe.return_code != 0 or len(lines) < 4:
            raise NativeUnsupportedError(f"the VM did not answer its first command: {probe}")
        self._guest_pid, tar, login_dir, runtime = lines
        if not tar:
            raise NativeUnsupportedError("the image has no tar, which file transfers need")
        config = json.loads(runtime) if runtime.strip() else None
        # Without a WORKDIR, Docker starts in / and Luxor in the user's home.
        self.workdir = login_dir if config is None else config.get("working_dir") or "/"
        self.entrypoint = (config or {}).get("entrypoint") or []
        if self.workdir != "/":
            await self._shell(f"mkdir -p {shlex.quote(self.workdir)}", timeout_sec=30)
        if self.entrypoint:
            await self._run(
                ["sh", "-c", ENTRYPOINT_SCRIPT, "harbor", self.workdir]
                + self.entrypoint
                + KEEPALIVE,
                timeout_sec=30,
                privileged=False,
                env=env,
                cwd="/",
            )

    # ── Exec ─────────────────────────────────────────────────────────────

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None,
        env: dict[str, str] | None,
        timeout_sec: int | None,
        user: str | int | None,
    ) -> ExecResult:
        try:
            account = None if user is None else await self._account(str(user))
        except UnknownUserError as exc:
            return ExecResult(stderr=f"{exc}\n", return_code=1)
        guest_pid = self._guest_pid
        try:
            result = await self._run(
                ["sh", "-c", EXEC_SCRIPT, "harbor", cwd or self.workdir, uuid4().hex, command],
                timeout_sec=timeout_sec,
                privileged=False,
                env=env,
                user=account,
                # The script changes to the task's directory; Luxor's default one may
                # be /root, where other users can't even start.
                cwd="/",
            )
        except SandboxError:
            if not await self._guest_restarted_since(guest_pid):
                raise
            return ExecResult(
                stderr="Killed: every process in the VM was terminated\n",
                return_code=SIGKILL_EXIT_CODE,
            )
        if result.return_code < 0:
            result.return_code = SIGKILL_EXIT_CODE
        return result

    async def _guest_restarted_since(self, guest_pid: str) -> bool:
        """Whether Luxor's guest agent restarted, as after root runs ``kill -9 -1``.

        In a container that only ends the container's processes. Here it also ends
        the agent the command ran under, which comes back within a few seconds.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + GUEST_RESTART_TIMEOUT_SEC
        while True:
            try:
                result = await self._shell('echo "$PPID"', timeout_sec=5)
                break
            except SessionTerminatedError:
                return False
            except (SandboxError, RuntimeError):
                if loop.time() >= deadline:
                    return False
                await asyncio.sleep(0.5)
        self._guest_pid = (result.stdout or "").strip()
        return self._guest_pid != guest_pid

    async def _account(self, user: str) -> str:
        if user in ("root", "0"):
            return "root"
        async with self._accounts_lock:
            if user not in self._accounts:
                tables = [
                    (await self._shell(f"cat {path} 2>/dev/null", timeout_sec=30)).stdout or ""
                    for path in ("/etc/passwd", "/etc/group")
                ]
                account = resolve_account(user, *tables)
                if account.passwd_entry:
                    await self._shell(
                        f"printf %s {shlex.quote(account.passwd_entry)} >>/etc/passwd",
                        timeout_sec=30,
                        check=True,
                    )
                self._accounts[user] = account.name
            return self._accounts[user]

    async def _shell(
        self, script: str, *, timeout_sec: int, cwd: str | None = "/", check: bool = False
    ) -> ExecResult:
        """Run a script as root. Images only promise /bin/sh."""
        result = await self._run(
            ["sh", "-c", script], timeout_sec=timeout_sec, privileged=True, cwd=cwd
        )
        if check and result.return_code != 0:
            raise RuntimeError(
                f"Luxor VM command failed with exit code {result.return_code}: "
                f"{(result.stderr or result.stdout or '').strip()[-2000:]}"
            )
        return result

    # ── File transfer ────────────────────────────────────────────────────

    @asynccontextmanager
    async def _staged(self, source: Path, suffix: str = "") -> AsyncIterator[str]:
        """Upload *source* to a temporary path. The body removes it, unless it fails."""
        staged = f"/tmp/.harbor-{uuid4().hex}{suffix}"
        try:
            async with self._transfer_deadline():
                await self._sandbox.fs.write_stream(
                    staged, _read_chunks(source), mode=0o600, user="root"
                )
            yield staged
        except (Exception, asyncio.CancelledError):
            await self._remove(staged)
            raise

    async def _remove(self, path: str) -> None:
        """Best-effort and brief, so it neither hides nor holds up what led to it."""
        try:
            async with asyncio.timeout(CLEANUP_TIMEOUT_SEC):
                await self._shell(f"rm -f {path}", timeout_sec=CLEANUP_TIMEOUT_SEC)
        except Exception as exc:
            logger.debug(f"Removing {path} from the VM failed: {exc}")

    @asynccontextmanager
    async def _transfer_deadline(self) -> AsyncIterator[None]:
        try:
            async with asyncio.timeout(self._transfer_timeout_sec):
                yield
        except TimeoutError as exc:
            raise RuntimeError(
                f"File transfer timed out after {self._transfer_timeout_sec} seconds"
            ) from exc

    async def _fetch(self, path: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{target.name}.{uuid4().hex}")
        try:
            with partial.open("wb") as sink:
                async with self._transfer_deadline():
                    async for chunk in self._sandbox.fs.read_stream(path, user="root"):
                        await asyncio.to_thread(sink.write, chunk)
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        source = Path(source_path)
        mode = f"{source.stat().st_mode & 0o777:o}"
        async with self._staged(source) as staged:
            # cp rather than a direct write: it follows symlinks and replaces running binaries.
            await self._shell(
                f"s={shlex.quote(staged)} t={shlex.quote(target_path)}\n"
                f'[ ! -d "$t" ] || t=$t/{shlex.quote(source.name)}\n'
                f"mkdir -p {shlex.quote(posixpath.dirname(target_path) or '/')} "
                f'&& cp -f "$s" "$t" && chmod {mode} "$t"\n'
                'rc=$?; rm -f "$s"; exit $rc',
                timeout_sec=self._transfer_timeout_sec,
                check=True,
            )

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "upload.tar"
            pack_dir_to_file(source_dir, archive, compress=False)
            target = shlex.quote(target_dir)
            async with self._staged(archive, ".tar") as staged:
                # -o: files belong to root, not to whichever ids the Harbor host uses.
                await self._shell(
                    f"mkdir -p {target} && tar -xof {staged} -C {target}; "
                    f"rc=$?; rm -f {staged}; exit $rc",
                    timeout_sec=self._transfer_timeout_sec,
                    check=True,
                )

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        await self._fetch(source_path, Path(target_path))

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        packed = f"/tmp/.harbor-{uuid4().hex}.tar"
        try:
            result = await self._shell(
                f"tar -cf {packed} -C {shlex.quote(source_dir)} .",
                timeout_sec=self._transfer_timeout_sec,
            )
            if not _packed(result):
                raise RuntimeError(
                    f"Packing {source_dir} in the VM failed: {(result.stderr or '')[-2000:]}"
                )
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "download.tar"
                await self._fetch(packed, archive)
                extract_dir_from_file(archive, target_dir)
        finally:
            await self._remove(packed)

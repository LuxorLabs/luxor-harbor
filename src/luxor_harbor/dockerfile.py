"""Builds a task's Dockerfile once, as a Luxor template that later trials boot.

Luxor translates a single-stage Dockerfile into template build steps. The
template's name carries a hash of the environment directory and the VM size, so
every trial of the same task finds the same template, and an edit makes a new one.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path

from harbor.environments.definition import DOCKERFILE_NAME, environment_content_hash
from luxor_ai import (
    AsyncClient,
    ContainerImageNotReadyError,
    SandboxError,
    Template,
    TemplateBuild,
    TemplateBuildFailedError,
    TemplateExistsError,
    TemplateNotFoundError,
    TemplateSpec,
)

from luxor_harbor.native import NativeUnsupportedError

TEMPLATE_TAG = "harbor"
TEMPLATE_PREFIX = "harbor-"
# Changes whenever the same Dockerfile should build into a different template.
_FORMAT = "1"
# BuildKit's rule for a line that continues: one trailing backslash, not an escaped one.
_CONTINUES = re.compile(r"(?:^|[^\\])\\[ \t]*$")
# Syntax that instructions() doesn't follow.
_UNPARSED = re.compile(r"<<|^\s*#\s*escape\s*=", re.IGNORECASE | re.MULTILINE)

# Templates this process built, or rebuilt after another process's build failed.
_attempted: set[str] = set()
_locks: dict[tuple[asyncio.AbstractEventLoop, str], asyncio.Lock] = {}
# Luxor can take a moment to see a template that was just created.
ATTEMPTS = 5


def instructions(text: str) -> list[tuple[str, str]]:
    """The Dockerfile's instructions, each as its name and its text with continuation lines.

    Joining the texts gives back the Dockerfile.
    """
    found: list[tuple[str, str]] = []
    continued = False
    for line in text.splitlines(keepends=True):
        words = line.split()
        skipped = not words or words[0].startswith("#")
        if continued:
            name, body = found[-1]
            found[-1] = (name, body + line)
        else:
            found.append(("" if skipped else words[0].upper(), line))
        # Comments and blank lines don't end a continued instruction.
        if not skipped:
            continued = _CONTINUES.search(line.rstrip("\r\n")) is not None
    return found


def template_dockerfile(text: str) -> str:
    """The Dockerfile without its CMD, which Harbor replaces to keep a container up.

    Luxor would run it as the template's start command.
    """
    parsed = instructions(text)
    names = {name for name, _ in parsed}
    if "ENTRYPOINT" in names:
        raise NativeUnsupportedError("its Dockerfile sets an ENTRYPOINT")
    if "CMD" not in names:
        return text
    if _UNPARSED.search(text):
        raise NativeUnsupportedError("its Dockerfile has a CMD and a heredoc or escape directive")
    return "".join(body for name, body in parsed if name != "CMD")


def template_name(environment_name: str, environment_dir: Path, size: tuple[int, ...]) -> str:
    content = environment_content_hash(environment_dir)
    digest = hashlib.sha256(f"{_FORMAT}:{content}:{size}".encode()).hexdigest()[:12]
    slug = re.sub(r"[^a-z0-9]+", "-", environment_name.lower()).strip("-")[:30].strip("-")
    return f"{TEMPLATE_PREFIX}{slug or 'task'}-{digest}"


async def start_build(
    client: AsyncClient, name: str, environment_dir: Path, size: tuple[int, int, int]
) -> None:
    """Make sure template *name* is being built; raises ContainerImageNotReadyError if it is.

    Returns if the build finished in the meantime.
    """
    # Trials of one task start together; the first one uploads the build context.
    async with _locks.setdefault((asyncio.get_running_loop(), name), asyncio.Lock()):
        template = await _find(client, name) or await _create(client, name, environment_dir, size)
        build = template.latest_build
        if build is not None and build.state == "READY":
            return
        if build is not None and build.state == "FAILED" and name in _attempted:
            raise TemplateBuildFailedError(build.error or "the template build failed", build)
        if build is None or build.state == "FAILED":
            _attempted.add(name)
            build = await _build(client, template)
        raise ContainerImageNotReadyError(f"template {name} is being built", build.id)


async def _find(client: AsyncClient, name: str) -> Template | None:
    templates = await client.templates.list(tags=[TEMPLATE_TAG])
    return next((template for template in templates if template.name == name), None)


async def _create(
    client: AsyncClient, name: str, environment_dir: Path, size: tuple[int, int, int]
) -> Template:
    cpus, memory_mb, disk_gb = size
    dockerfile = template_dockerfile((environment_dir / DOCKERFILE_NAME).read_text())
    for attempt in range(1, ATTEMPTS + 1):
        try:
            spec = (
                TemplateSpec()
                .from_dockerfile(dockerfile, context=environment_dir)
                .resources(cpu_cores=cpus, memory_mb=memory_mb, disk_size_gb=disk_gb)
            )
            return await client.templates.create(name=name, spec=spec, tags=[TEMPLATE_TAG])
        except TemplateExistsError:
            if template := await _find(client, name):
                return template
            if attempt == ATTEMPTS:
                raise NativeUnsupportedError(
                    f"template {name} exists without Harbor's tag"
                ) from None
        except ValueError as exc:  # The SDK can't pack the context, or the server the Dockerfile.
            raise NativeUnsupportedError(f"Luxor can't build its Dockerfile: {exc}") from exc
        except SandboxError as exc:
            # Another process is uploading the same files.
            if "changed during the upload" not in str(exc) or attempt == ATTEMPTS:
                raise
        await asyncio.sleep(attempt)
    raise AssertionError("unreachable")


async def _build(client: AsyncClient, template: Template) -> TemplateBuild:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return await client.templates.build(template)
        except TemplateNotFoundError:
            if attempt == ATTEMPTS:
                raise
        await asyncio.sleep(attempt)
    raise AssertionError("unreachable")


def build_log_tail(exc: Exception, limit: int = 2000) -> str:
    """The end of a failed build's output."""
    events = getattr(getattr(exc, "build", None), "events", None) or ()
    log = "".join(event.data for event in events if getattr(event, "type", "") == "log")
    return log.strip()[-limit:]

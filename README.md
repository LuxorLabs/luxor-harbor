# luxor-harbor

Run [Harbor](https://github.com/harbor-framework/harbor) 0.32 agent evaluations on
[Luxor Sandbox](https://luxor.ai/docs/sandbox) VMs.

Harbor runs coding-agent harnesses (Codex, OpenCode, Claude Code, mini-swe-agent,
Terminus, …) against graded benchmarks such as Terminal-Bench 2.0. This package
adds Luxor as a place to run those trials: every trial gets its own Luxor VM.

## Quickstart

```bash
git clone <this repo> && cd luxor-harbor && uv sync   # not on PyPI yet
export LUXOR_API_KEY=lx_...

# Sanity check with the reference solution (no model needed)
uv run harbor run -t hello-world/hello-world -e luxor_harbor:LuxorEnvironment --agent oracle
```

The SDK is now `luxor-ai`. If you upgrade with pip, remove `tenki` first or use a
fresh virtual environment. Both packages install `luxor_ai`, so uninstalling one
after installing both breaks the other.

### Upgrading from 0.3

Single-container tasks now [boot their image directly](#booting-the-image-directly)
once Luxor has prepared it. Pass `--ek runtime=docker` to always run them in Docker,
as 0.3 did. Options that don't exist, such as a mistyped `--ek` name, are now errors.

### Upgrading from 0.2

0.3.0 removes the legacy names:

| Removed                                   | Use instead                                           |
| ----------------------------------------- | ----------------------------------------------------- |
| `tenki_harbor:TenkiEnvironment`           | `luxor_harbor:LuxorEnvironment`                       |
| the `tenki-harbor` command                | `luxor-harbor`                                        |
| `TENKI_API_KEY`, `TENKI_AUTH_TOKEN`       | `LUXOR_API_KEY`, `LUXOR_AUTH_TOKEN` (`tk_` keys work) |
| `TENKI_HARBOR_SNAPSHOT_ID`                | `LUXOR_HARBOR_SNAPSHOT_ID`                            |
| the `tenki-harbor` package (before 0.2.0) | `luxor-harbor` in dependency lines                    |

Run one model across several harnesses on Terminal-Bench 2.0:

```bash
export OPENAI_BASE_URL=https://your-inference-endpoint/v1
export OPENAI_API_KEY=...
# edit `your-model-id` in the config first
uv run harbor run -c examples/harness-matrix.yaml
uv run harbor view jobs/harness-matrix     # pass rates and full agent trajectories
```

Any harness can also be run on its own:

```bash
uv run harbor run -d terminal-bench@2.0 -e luxor_harbor:LuxorEnvironment \
  --agent codex --model openai/your-model-id --n-concurrent 16 \
  --ae OPENAI_BASE_URL=$OPENAI_BASE_URL --ae OPENAI_API_KEY=$OPENAI_API_KEY
```

## Booting the image directly

A single-container task with open network access boots its image as the Luxor VM, with
no Docker in between. The image is the task's prebuilt `docker_image`, or one Luxor
builds once from its Dockerfile. Setup takes about 3 seconds, against 20 to 30 with
Docker, and each command starts sooner. The first boot of an image on a Luxor host
takes longer, while the host downloads it.

Luxor prepares an image the first time a workspace uses it, which takes from under a
minute to a few minutes. Trials don't wait for that: they run in Docker, as described
in [How it works](#how-it-works), until the image is ready. Each combination of image,
CPUs, memory and disk is prepared separately, and so is each version of a Dockerfile
and the files next to it.

Choose with `--ek runtime=...`:

| `runtime`        | Behavior                                                                                           |
| ---------------- | -------------------------------------------------------------------------------------------------- |
| `auto` (default) | Boots the image directly if it is ready, and uses Docker otherwise                                 |
| `native`         | Waits for the image to be ready and never uses Docker. Tasks that need Docker fail with the reason |
| `docker`         | Always uses Docker                                                                                 |

Use `native` or `docker` when every trial of a comparison should run the same way. Each
trial's log says how it ran, and so does `luxor-harbor sessions`.

`auto` uses Docker, and logs why, for:

- Docker Compose tasks, and tasks that restrict the network in any phase.
- Images that unpack to more than 10 GB, or have no `/bin/sh` or no `tar`.
- Dockerfiles with several stages or an `ENTRYPOINT`, or with a `COPY` onto a base image
  that has no CA certificates, such as plain `ubuntu` and `debian`.
- Tasks whose files mention an SSH server. Luxor's own SSH
  server and web terminal hold ports 22 and 7681 when the image is the VM.
- `--force-build` with a Dockerfile, and runs that pass `image` or `snapshot_id`.
- Workspaces at their limit of prepared images, 100 by default.

Commands behave as they do in Docker: same working directory, users, exit codes,
background processes and image `ENTRYPOINT`. `root` is root on the whole VM, though, so
a task can load kernel settings or mount filesystems that a container couldn't.

The VM's disk is the task's storage plus 10 GB for the image; `disk_size_gb` overrides it.

With `auto`, the first use of an image pulls it twice: once for Docker and once to
prepare it. Later trials don't pull it at all. For a large dataset on Docker Hub, which
limits anonymous pulls, start with `runtime=native` or add a Docker Hub login as below.

Luxor deletes a prepared `docker_image` after 14 days without use. Images built from
Dockerfiles stay until you delete them:

```bash
uv run luxor-harbor cleanup --images
```

### Private images

Add a login for the registry to the workspace, with an API key that has Secrets access,
and Luxor uses it to prepare the image:

```bash
luxor registry credential add ghcr.io --username you --password-stdin < token.txt
```

If the workspace has several logins for that registry, pass the one to use with
`--ek registry_credential=<credential id>`. Docker in the VM has no registry logins, so
the first trial of a private image waits for Luxor to prepare it.

## How it works

Tasks that don't boot directly run under Docker inside the VM:

1. Create a Luxor session sized to the task (`cpus`, `memory_mb`, `storage_mb`).
2. Install and start Docker in the VM (about 12 s on the base image).
3. `docker pull` the task's `docker_image`, or `docker build` its Dockerfile.
4. Route Harbor's `exec` and file transfers into that container with
   `docker exec` / `docker cp`.
5. Terminate the session when the trial ends.

Tasks that ship `environment/docker-compose.yaml` (or runs that pass
`--extra-docker-compose`) start the whole stack with `docker compose` in the VM
instead. Harbor's commands and file transfers go to the `main` service; sidecar
artifacts and verifier collect hooks reach the other services.

Sessions are tagged `harbor` and carry the Harbor session id in their metadata.

## Faster startup

Bake Docker, Docker Compose and the image of the egress sidecar that enforces
network allowlists into a Luxor snapshot once per workspace, and every trial
skips the Docker install (median setup on Terminal-Bench drops from 28 s to
19 s):

```bash
uv run luxor-harbor prepare
export LUXOR_HARBOR_SNAPSHOT_ID=<printed snapshot id>
```

Snapshots prepared before Compose support lack the Compose plugin; Compose
trials install it on start. Run `prepare` again to skip that step.

## Terminal-Bench 2.0 results

Harbor's `oracle` agent (each task's reference solution) on Luxor production,
all 89 tasks, 16 trials at a time: **79 pass**. The other 10 fail for reasons in
the tasks themselves, not the environment:

| Reason                                                                 | Tasks                                                                                                           |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Pinned apt/CRAN packages no longer published                           | `qemu-startup`, `qemu-alpine-ssh`, `make-doom-for-mips`, `build-pmars`, `rstan-to-pystan`, `mcmc-sampling-stan` |
| Oracle also fails on local Docker                                      | `protein-assembly`, `build-cython-ext`                                                                          |
| Upstream site returns 403                                              | `build-pov-ray`                                                                                                 |
| Intermittent gloo hang in the full suite (each test passes on its own) | `torch-tensor-parallelism`                                                                                      |

## Options

Pass with `--ek key=value` on `harbor run`, `--environment-kwarg key=value` on
`harbor trial start`, or under `environment.kwargs` in a job config.

| Option                  | Default                                                     |                                                                                                     |
| ----------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `max_duration_sec`      | `7200`                                                      | Hard VM lifetime, so a crashed run can't leak a VM. Capped by the workspace limit.                  |
| `disk_size_gb`          | task storage + 30 GB, min 50; + 10 GB when booting directly | VM disk, which also holds the image layers.                                                         |
| `image` / `snapshot_id` | `LUXOR_HARBOR_SNAPSHOT_ID`, else the Luxor base image       | Start the VM that runs Docker from a Luxor image or snapshot, e.g. one from `luxor-harbor prepare`. |
| `base_url`              | `LUXOR_API_ENDPOINT`, else `https://api.luxor.ai`           | Luxor API endpoint.                                                                                 |

Credentials are read from `LUXOR_AUTH_TOKEN`, then `LUXOR_API_KEY`.
`LUXOR_API_KEY` is only used when it starts with `lx_` or `tk_`; any other value
is ignored.

## Supported today

| Feature                                                           | Status                                |
| ----------------------------------------------------------------- | ------------------------------------- |
| Prebuilt `docker_image` tasks (all of Terminal-Bench 2.0)         | Yes                                   |
| Dockerfile tasks                                                  | Yes                                   |
| `network_mode = "no-network"`, including switching between phases | Yes                                   |
| `docker-compose.yaml` tasks and `--extra-docker-compose`          | Yes                                   |
| `network_mode = "allowlist"`, including switching between phases  | Yes, also in Compose tasks            |
| Hostnames, `*.` wildcards, IPv4 addresses and CIDRs in allowlists | Yes                                   |
| IPv6 addresses and CIDRs in `allowed_hosts`                       | No; rejected before the VM starts     |
| GPUs, Windows                                                     | No                                    |
| Up to 16 vCPU, 64 GB memory, 100 GB disk per trial                | Larger tasks are rejected, not shrunk |

A VM has whole cores, so fractional `cpus` round up: `cpus = 0.5` gets 1 core.

## Network allowlists and no-network

When any phase of a trial uses `network_mode = "allowlist"`, the task runs
behind Harbor's egress-control sidecar, the same one Harbor's local Docker
environment uses. The sidecar owns the network namespace of the task container
and only lets TCP through to allowed hostnames (matched on TLS SNI or HTTP
`Host`) and IP ranges. DNS is filtered by name, and outgoing pings require an
allowed IP address or range. Every policy switch between the
agent and verifier phases, `public` and `no-network` included, runs
`network-policy` inside the sidecar.

Single-container tasks that only use `public` and `no-network` don't start the
sidecar: `no-network` takes the container off Docker's bridge, leaving only
loopback up.

Compose tasks start the sidecar, as a Compose service, whenever any phase uses
`no-network` or `allowlist`. As in Harbor's Docker environment, `main` and
every service that declares neither `network_mode` nor `networks` share its
network namespace, so the policy covers all of them, and they reach each other
on `localhost`. Services that declare their own networking keep it and are not
restricted. Their service names still resolve through the sidecar. Under
`no-network` the sidecar blocks external DNS and pings. Compose tasks that are always
`public` don't start the sidecar, and don't advertise runtime policy switches.

The VM itself is not restricted, so `docker pull`, `docker build` and package
installs during setup still work.

The sidecar adds a few seconds to each trial that uses it: about 4–12 s to the
start of a Compose task with a restricted policy, mostly building its image and
waiting for it to be healthy. A snapshot from `luxor-harbor prepare` already has
the image.

### Troubleshooting

- **`cannot enforce network allowlists`**, or the sidecar **stopped before
  applying the initial network policy**: the VM kernel rejected the sidecar's
  nftables rules. The error includes the sidecar's output. The trial stops
  before the agent runs instead of running without restrictions.
- **An allowed host is unreachable**: allow every host the client ends up
  talking to, including redirect targets and CDN hostnames.
- **`network_mode='allowlist' with IPv6 ... is not supported`**: Luxor VMs have
  no IPv6 egress; use hostnames or IPv4 entries.

## Debugging a task

Open a shell in a task's environment, with the [luxor CLI](https://luxor.ai/docs/sandbox/cli)
installed:

```bash
uv run harbor task start-env -p path/to/task -e luxor_harbor:LuxorEnvironment -i
```

The VM keeps running after you leave the shell, until `max_duration_sec`; the command
prints how to end it sooner.

## Cleanup

If a Harbor process is killed, its VMs still stop at `max_duration_sec`. To
end them sooner:

```bash
uv run luxor-harbor sessions   # list active Harbor sessions
uv run luxor-harbor cleanup    # terminate them
```

## Development

```bash
uv sync
uv run pytest                                 # unit tests, offline
LUXOR_API_KEY=lx_... uv run pytest -m live    # creates real Luxor VMs
uv run ruff check . && uv run ruff format .
```

# luxor-harbor

Run [Harbor](https://github.com/harbor-framework/harbor) agent evaluations on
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

## How it works

Luxor VMs boot Luxor images, not OCI images, so the task's container runs under
Docker inside the VM:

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

Pass with `--ek key=value` or under `environment.kwargs` in a job config.

| Option                  | Default                                               |                                                                                    |
| ----------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `max_duration_sec`      | `7200`                                                | Hard VM lifetime, so a crashed run can't leak a VM. Capped by the workspace limit. |
| `disk_size_gb`          | task storage + 30 GB, min 50                          | VM disk, which also holds the image layers.                                        |
| `image` / `snapshot_id` | `LUXOR_HARBOR_SNAPSHOT_ID`, else the Luxor base image | Start from a Luxor image or snapshot, e.g. one from `luxor-harbor prepare`.        |
| `base_url`              | `LUXOR_API_ENDPOINT`, else `https://api.luxor.ai`     | Luxor API endpoint.                                                                |

Credentials are read from `LUXOR_AUTH_TOKEN`, then `LUXOR_API_KEY`.
`LUXOR_API_KEY` is only used when it starts with `lx_` or `tk_`; any other value
is ignored.

## Supported today

| Feature                                                           | Status                                |
| ----------------------------------------------------------------- | ------------------------------------- |
| Prebuilt `docker_image` tasks (all of Terminal-Bench 2.0)         | Yes                                   |
| Dockerfile tasks (built in the VM)                                | Yes                                   |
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
`Host`) and IP ranges; DNS and ICMP stay open. Every policy switch between the
agent and verifier phases, `public` and `no-network` included, runs
`network-policy` inside the sidecar.

Single-container tasks that only use `public` and `no-network` don't start the
sidecar: `no-network` takes the container off Docker's bridge, leaving only
loopback.

Compose tasks start the sidecar, as a Compose service, whenever any phase uses
`no-network` or `allowlist`. As in Harbor's Docker environment, `main` and
every service that declares neither `network_mode` nor `networks` share its
network namespace, so the policy covers all of them, and they reach each other
on `localhost`. Services that declare their own networking keep it and are not
restricted. Under `no-network` the sidecar still answers DNS and lets ICMP
through, as in Harbor's Docker environment. Compose tasks that are always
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

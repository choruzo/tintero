# Experimental memory planning for Mini

The optional planner runs once per worker launch, including a restart or
the first request to a deferred worker. Choose the mode on the native
HTTP server command line. A configuration file on its own cannot enable it.

| `--experimental-memory` | Effect |
| --- | --- |
| `off` (default) | Start the configured worker. No planner, calibration read or lease. |
| `shadow` | Log an estimate and start the same command with the same environment. No lease, retry or policy change. |
| `apply` | On a dedicated worker, admit an eligible plan or retain the original command. Check a candidate before serving. |

The manager never selects a different device, changes KV precision,
moves experts, alters sampling, or changes strategy during a request.
It does not deploy services or run a benchmark at startup.

## Scope

The only modeled cases are a single editor and four readers on a dedicated
Linux HIP worker with a Ryzen 9 9900X and a 250 W gfx1201 card. The Mini FP8
prefill preset, explicit controls, command geometry, calibration and permission
checks live in [the launch profile](../serve/memory/profile.py). The estimates
are specific to the measured configurations. A suggested policy does not prove
a latency improvement, a quality guarantee or sufficient memory on another host.

Use a [dedicated server](PREFIX-REPLAY.md#one-trust-boundary-per-worker)
with one API key and a `TINTERO_WORKER_DOMAIN`. The frontend binds the planner
to the derived worker identity before startup. A missing or changed identity
disables the shadow forecast and prevents an apply launch. A catalog, when supplied, must be a private local file
containing only explicitly approved token prefixes. A request cannot grant
permission, change a catalog or supply a launch forecast. A positive sharing
forecast grants no permission and does not activate shared pages.

If observer setup fails, correct the configuration or permissions and
restart the entire HTTP server. Reloading the model alone keeps the same
disabled observer.

After successful setup, the observer checks the worker binding, effective
command and environment, file access and catalog identity at each launch.
A failed check clears the previous forecast and logs a reason. Restoring
the original inputs allows a new forecast at the next launch. Changing the
authorized scope or catalog requires a new declaration and server restart.

The tests use simulated hardware and calibration. The [doctor interface](DOCTOR.md)
supplies the exact visible RAM constraint when available. The optional
[Linux HIP adapter](../serve/memory/hip_facts.py) reuses the same probe and
AMD telemetry for the actual PCI path. Its operator-invoked calibration is
separate from startup. No observation launches a probe or changes a device
setting. Leave the feature off outside this specific test profile.

## Example on the reference host

First [measure the link](DOCTOR.md#optional-mini-link-calibration) with the
same device visibility, exact binary and model you will serve. Use a private
copy of the [prefill preset](inkling2-mini/ik2-mini-gfx1201-prefill.json).
Configure its paths, top-level `api_key` and `env.TINTERO_WORKER_DOMAIN`.
For one editor, add these [profile controls](DOCTOR.md#check-a-proposed-mini-launch-offline)
to the existing `env` object, keeping the preset values. Set `IK2_WARM`
to an empty string explicitly. Omitting it allows a mutable warm profile.

```json
{
  "IK2_KV_SLABS": "0", "IK2_PAGED_KV": "0", "IK2_RELB": "1",
  "IK2_SUFFIX": "0", "IK2_SPEC_SUFFIX": "0", "IK2_SPARSE_DECODE": "0",
  "IK2_ABLATE_MODE": "off", "IK2_GRAPH": "1", "ROCBLAS_USE_HIPBLASLT": "0",
  "IK2_BATCH": "1", "IK2_CACHE_SLOTS": "1", "IK2_WARM": ""
}
```

For four readers set both `IK2_BATCH` and `IK2_CACHE_SLOTS` to `"4"`
and use `--max-context 40960 --chunk 1024` in the worker arguments.
Leave both `TINTERO_PREFIX_SCOPE` and `TINTERO_PREFIX_PERSIST_DIR` unset,
including in the server's environment. The server derives the scope.
Neither forecast profile supports disk prefix persistence. The optional
catalog lists authorized token IDs and is separate from the disk store.
For a single editor the maximum context is 32768 and the chunk size is
4096. Use the following top-level fields, substituting the private absolute
calibration path. Keep the forecast consistent with your workload.

```json
{
  "sampling": {"temperature": 0, "top_p": 1},
  "memory_policy": {
    "calibration": "/private/calibration.json",
    "quality": "original",
    "workload": {
      "sessions": 1, "prompt_tokens": 15845, "output_tokens": 32,
      "shared_tokens": 11888, "reuse_percent": 100, "cache_mib": 1024
    }
  }
}
```

```sh
python3 -m serve.server --engine tintero --host 127.0.0.1 \
    --config /private/mini.json --experimental-memory shadow
```

The default quality policy retains the original plan. Only use `evaluated`
for a workload and profile you have validated. An optional four-reader
catalog must be inside the dedicated operator's `scope-<worker digest>`
directory (owned by the worker account, mode `0700`, stable trusted
ancestors). The [catalog file](BATCH-PREFIX.md) must belong to that same
account, have one link and use mode `0400` or `0600`. Leave the catalog
out to observe a worker without prefix grants.
Do not place keys, the worker digest or catalog contents in a replay file.

## Offline verification

Run these checks without a GPU.

```sh
python3 -B -m unittest serve.test_memory_profile serve.test_memory_observation
```

A successful observation emits a local `[tintero] memory` line with a JSON
object. A missing input produces a reason and a null trace. The fields
`claimed=false`, `attempts=0` and `applied=null` reflect the absence of an
allocation or a policy change. Keep local logs private. To check a decision,
save only the inner `trace` object from a valid observation as `trace.json`.

```sh
python3 -m serve.memory.replay check trace.json
python3 -m serve.memory.replay check trace.json --limit-mib ram 4096
```

The second command simulates a smaller budget and leaves the original
record unchanged. The reader verifies the saved decision before simulation.
Remove the optional flag and restart to stop observation.

## Try a plan in an isolated test worker

Check the shadow trace and the operator's permissions first. Always run
a separate instance on a private port with a single configured API key.
The same key authorizes all grants on this worker. To revoke access,
drain it and stop the entire HTTP server. Provision a new identity and
private files before starting again. A child reload cannot change the
authenticated domain.

Set `quality` to `evaluated` only after checking the matching workload and
model. This opts into strategies that can change rounding or reuse. Use
`latency_ms` to cap the **estimated upper cost of the declared workload**
and `limit_mib` to lower the observed RAM or GPU budget. These admission
limits are not quotas on the original engine. If no plan is admitted,
`native_checks` means that the unmodified command is subject to the
engine's own memory checks.

```sh
python3 -m serve.server --engine tintero --host 127.0.0.1 --port 8181 \
    --config /private/mini.json --experimental-memory apply
```

- With one editor the only alternative is `points`, an interior checkpoint
  every 4096 tokens. It uses no batch catalog. Exact repeats may require
  recomputing the last segment. Set neither a checkpoint interval nor
  persistence flags when asking the planner to choose.
- With four readers use total context 40960, chunk 1024 and four cache
  slots. Supply an operator-approved `memory_policy.catalog` as described in
  [batch prefix grants](BATCH-PREFIX.md). Omit the manual `IK2_BATCH_PREFIX*`
  and parking flags. Mixing manual grants with managed apply is an error.
  A catalog permits host copies. Page loans additionally require explicit
  `share_pages: true`. The forecast checks for an approved prefix of the
  declared length. The engine compares the actual token IDs before reuse.
  Equal lengths alone cannot authorize a hit. The managed batch bypasses
  frontend prompt memoization and reasoning restoration, including during
  fallback. This does not isolate clients using the same API key.

For example, the following declaration describes four readers of one
document, with 8192 approved initial tokens in the private catalog. Set the
paths and measure actual reuse before using this as an estimate.

```json
{
  "sampling": {"temperature": 0, "top_p": 1},
  "memory_policy": {
    "calibration": "/private/calibration.json",
    "quality": "evaluated",
    "catalog": "/private/scope-<worker digest>/approved.csv",
    "workload": {
      "sessions": 4, "prompt_tokens": 8344, "output_tokens": 75,
      "shared_tokens": 8192, "reuse_percent": 100,
      "cache_mib": 1024, "share_pages": true
    }
  }
}
```

## Candidate admission boundary

Only `--experimental-memory apply` invokes the
[startup transaction](../serve/memory/launch.py). Both `off` and `shadow`
bypass it. Its host tests use protocol fixtures and simulated hardware
observations.

For cooperating Linux HIP Mini workers the transaction takes an exclusive
per-account lease in `/run/user/<uid>` before sampling free capacity, even
for a declined alternative. The directory must be private (mode `0700`)
and stable. Keep the lock file in place. Busy or unusable leases stop
the launch. Separate users, unmanaged launches and containers still need
an external scheduler. The process holds the lease through
the child's inherited descriptor. A page grant travels in a sealed read-only
snapshot. A checkpoint candidate needs no catalog. Before a candidate can
enter service it must match the calibrated executable, runtime, device,
geometry, placement and memory envelope.

The [native HIP fields](SETTINGS.md#inkling-plan-fields) `plan_pci` and
`plan_hip` are optional for ordinary startup. If either is missing, the
transaction cannot verify the candidate and must decline it. The original
worker can still start without these fields after successful cleanup.

For four readers, a worker must report `batch_prefix`, `prefix_policy`,
`prefix_ttl` and `prefix_device_mib` after loading the approved catalog.
A worker that reports only the memory plan cannot confirm either `copy`
or `share`. The transaction rejects the candidate before serving a request.
The single-editor checkpoint path does not require batch support.

Cancellation and uncertain cleanup stop the transaction. A rejected
candidate permits at most one original start after reaping the child,
closing its pipes, reacquiring the lease and checking for reclaimed memory.
If another worker holds the lease, startup stops. A later load must still
check fresh memory readings before it can start the original worker.
The 180-second deadline applies to a managed child while waiting for
readiness and checking its receipt. It cannot interrupt filesystem reads
in the parent or bound the time needed to finish cleanup. No application
request enters this boundary. It cannot retry a generation.

The trace records the forecast. `applied` reports the confirmed choice
or `original` on a successful fallback. Inspect the reason and attempt
count as well. If a candidate fails to start or publish its readiness,
the supervisor disables new overrides until the HTTP server restarts.
Losing a worker unexpectedly has the same effect. A planned unload allows
a new decision at the next launch. To roll back, drain and restart with `off`.
Keep the worker's authentication and storage restrictions in place.

## Evidence and limits

A candidate must beat the original by more than 1.05× even at opposite
ends of the estimated cost ranges. Admission uses the larger of the two
peak reservations in each pool, since any retry must run sequentially.
The native engine still checks its own plan. A forecast is not a measured
speedup or a general quality guarantee.

In the earlier four-workload study the mixed cycle averaged 70.52 s for
apply and 71.23 s for the best fixed strategy per worker geometry. Both
had 141 correct responses across 12 cycles. Charging a single 8.77 s
calibration to apply across those cycles removed the small advantage.
None of the four individual comparisons against the best fixed strategy
cleared the study's speed threshold. These are historical results from
the research implementation on the reference system. They do not measure
this patch. Evaluate against a well-tuned fixed plan and include calibration
when deciding whether to opt in.

Run the boundary tests without a GPU.

```sh
python3 -B -m unittest serve.test_memory_lease serve.test_memory_attempt serve.test_memory_profile
python3 -B -m unittest serve.test_memory_launch
```

### Recovery checks

`serve.test_memory_launch` runs real subprocesses with a synthetic
line protocol and simulated memory readings. On Linux it exercises
load cancellation, an incomplete readiness line, a helper retaining
an inherited pipe, context resize, memory pressure after launch, and
worker loss. It checks that a mismatched catalog or changed binding
cannot restore a grant and that the fallback inherits no catalog.
These checks do not replace native token and logit comparisons. For a
manual change of operator or permissions, drain requests, stop all
workers for that domain and restart the entire HTTP server.

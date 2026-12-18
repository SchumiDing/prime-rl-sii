# Live rollout failover

See [independent recovery](LIVE_RECOVERY.md) for trainer retries and resumable Mooncake policy transfer.

An independent inference host can disappear during generation. The trainer keeps
its optimizer state, the environment keeps the tool session, and another current
replica accepts the interrupted generation. A returning replica pulls the policy
from a checkpoint plus one cumulative patch. This is opt-in.

## Failure boundary

| Runs with the trainer or on stable hosts | Runs on each replaceable host |
| --- | --- |
| Mooncake Master, gateway, orchestrator, env workers and tool sessions | One independently addressed vLLM deployment |
| Replay writers, storage relays and durable replay backing | Model weights, local KV cache and unfinished decode |
| Rank zero's CPU patch process and private local disk | Access to the run's shared broadcasts and checkpoints |

Use at least two replica origins. Keep TP and EP groups inside each replica.
Give inference its own failure domain in the scheduler. A gang job that tears
down the trainer on a rollout exit defeats application-level failover.
Keep at least one compatible replica available. Losing capacity can reduce
throughput and delay batches. If all replicas disappear, requests wait up to the
configured timeout. Losing the trainer, gateway, master or the only copy of a
tool session requires separate recovery. See [checkpoint recovery](RECOVERY.md).

## Start a run

Use [prepare.sh](prepare.sh) and the resulting runtime for every role. The
fixed-membership [run.sh](run.sh) smoke test uses synchronous receipts and a
different host layout. Use separate processes for this deployment.

1. Put the [patched Mooncake Master](master/README.md) on a trainer host.
   Configure the same master endpoint and job secret on every Mooncake client.
   Use [durable replay](RECOVERY.md#enable-for-a-run) for retained payloads.
   Keep the only copy of an offloaded object off replaceable inference hosts.
2. Start the gateway on that trainer host with the example below. Adjust paths,
   addresses and timeouts for the job. Keep the service on a private network.
   The example binds loopback for colocated clients. For remote env workers,
   use a reachable private address and restrict ingress to the job.
3. Launch independent inference servers using the same model, tokenizer, boot
   revision, precision, weight layout and shared absolute paths. Configure their
   pull directory as shown below. Launch or replace each server independently.
4. Launch the trainer and orchestrator with the three environment variables
   below. The gateway must be the only policy endpoint. Keep the same origin
   URL when replacing a replica. The gateway detects its return automatically.

Example gateway configuration in `/private/job/gateway.json`

```json
{
  "host": "127.0.0.1",
  "port": 18070,
  "replicas": ["http://192.0.2.10:8000", "http://192.0.2.11:8000"],
  "broadcast_dir": "/gpfs/experiments/rl-17/broadcasts",
  "state_dir": "/local/rl-17/work",
  "probe_interval_s": 1,
  "probe_timeout_s": 3,
  "request_timeout_s": 1800,
  "master_bin": "/opt/mooncake/mooncake_master",
  "master_config": "/private/job/master.json",
  "master_args": ["--rpc_address=192.0.2.4", "--port=50051", "--metrics_port=9003"]
}
```

The gateway starts the native master with `MC_R3_CONFIG`. Set `master_home` to
its Python prefix if the embedded interpreter needs a separate Python home and
library path. Omit the three master fields if a trainer-side supervisor already
owns that master. Start only one master per run.

```bash
# From the prepared runtime, with its dependencies installed
umask 077
export PYTHONPATH="$PWD/src:$PWD/packages/prime-rl-configs/src${PYTHONPATH:+:$PYTHONPATH}"
uv run python -m prime_rl.transports.r3p2p.rollout_gateway /private/job/gateway.json
```

In each standalone inference configuration used by `uv run inference @ replica.toml`

```toml
[weight_broadcast]
type = "filesystem"
pull_from = "/gpfs/experiments/rl-17/broadcasts"
```

In the existing RL config used by the single-host trainer launcher, omit the
managed `[inference]` section. Set the following shared fields and keep the
model, training, environment and deployment settings of the run.

```toml
output_dir = "/gpfs/experiments"

[run]
name = "rl-17"

[rollout_transport]
retain = true

[ckpt]
interval = 5

[weight_broadcast]
type = "filesystem"
pull = true

[weight_broadcast.delta]
interval = 5
```

```bash
# In the trainer/orchestrator shell
umask 077
unset PRL_SYNC_RECEIPTS
export PRL_ROLLOUT_GATEWAY_URL=http://127.0.0.1:18070
export PRL_ROLLOUT_STATE_DIR=/local/rl-17/work
export PRL_ROLLOUT_PATCH_DIR=/local/rl-17/weights
uv run rl @ my-run.toml
```

For separately launched trainer ranks and orchestrator, propagate the same
resolved output directory, retention, pull and delta configuration. Only trainer
rank zero owns the patch directory. Use a fresh private absolute directory per
run. The stock multi-node SLURM template with zero managed inference nodes
assumes fake data and does not implement this external-replica deployment.
Pull mode excludes LoRA, split prefill/decode, draft swaps and the orchestrator's
synchronized rollout-checkpoint option. Use independent endpoints without
Dynamo discovery. Mooncake continues to transport replay data. This policy
update path uses shared files and avoids a fixed receiver quorum.

## Dispatch and replay

The [runtime patch](patches/mooncake-rollout-ha.patch) journals each live-policy
episode under `work/episodes` before entering the environment, including its
dispatch ID, group, task, sampling parameters, run and restore reference.
The [gateway](../../../src/prime_rl/transports/r3p2p/rollout_gateway.py) writes
the request body, route, session ID, selected origin, version and attempt to
`work/requests` before forwarding. Records are private and fsynced. They contain
prompts and may contain sensitive task data. HTTP credentials and query strings
are excluded. Normal completion and cancellation release the active records.

Health and served-version probes run independently of data sockets. An origin
must reach the gateway's highest observed committed policy before it can serve
generation. The gateway also checks finished versions at startup. A trace's
session ID determines its preferred healthy origin. Other requests use a
least-busy origin. A lost connection, failed heartbeat, selected transient HTTP
status or truncated SSE stream triggers replay from the saved body. A complete
response is buffered before delivery, increasing first-token latency and memory
use. This gives the caller a single complete response even if two servers did
work. Sampling may differ on retry. Tool invocations already performed by the
live environment are outside that retry. There is no restoration of a dead
server's KV cache, partial tokens or RNG state. The journals do not independently
restart the orchestrator or its tool sessions.

## Weight recovery

- After every rank finishes its sparse parts, the trainer commits `.finished`.
  Rank zero sends a small path record to a separate CPU process. The ordinary
  adjacent-version update path stays in place for live engines.
- The [patch process](../../../src/prime_rl/transports/r3p2p/rollout_patch.py)
  streams compressed rank parts, groups changes by tensor and flattened offset,
  and sums raw-bit differences modulo the storage width. It drops cancellations
  and writes a single sparse delta with the latest checksums. Disk scratch and
  fixed-size tensor windows avoid loading the entire model in RAM. Rewriting a
  large accumulated patch can still be I/O intensive.
- Before the first checkpoint, the base is the original boot model. A checkpoint
  forces an inference-layout anchor at the same step. After the trainer's DCP
  wait, committed metadata and all anchor markers, the worker retains the
  inference shards beside the checkpoint using hard links or copies. It swaps
  `current.json` atomically to the new base before deleting the previous local
  aggregate. Cleanup protects versions still needed by the worker.
- A lagging vLLM TP leader can request the aggregate via `.want-patch`. The
  worker exports it atomically on demand to shared storage. TP ranks load the
  same anchor, apply the patch and verify the resulting weights. The existing
  broadcast chain remains the fallback while compaction is behind, on timeout
  or after a failed apply. The engine publishes its served version after success.

## Verification

[Three-host CPU test](training/bench_rollout_failover.py) · [Recorded result](training/rollout-failover-results.json)
· [Regression tests](training/test_rollout_failover.py)

The test used one trainer, a native patched master and two HTTP generation
fixtures on separate hosts. It ran AdamW on a small FP32 tensor with two
encoded shards, Prime-RL's real weight sender commit hook, admin plane, pull
receiver, sparse codec, patch process, gateway and PyTorch DCP. It replaced
the GPU encoder and vLLM decoding with CPU fixtures.

| Event | Checked result |
| --- | --- |
| First server exits mid-request | Persisted request digest matches the replay on the second server |
| Trainer advances through steps 1–4 | One trainer process, same master epoch, matching policy hashes |
| First origin returns before loading | Excluded until it loads checkpoint 2 and the 16,163-byte cumulative patch to step 4 |
| Second server exits mid-request | First server accepts the retry and serves step 5 |
| Checkpoint 5 commits | Base advances to 5, local patch bytes drop to zero |

For reproduction, give the three machines a fresh shared directory `ROOT`,
a private 32-byte `ROOT/secret` and a `ROOT/hosts.json` with keys `trainer`,
`first`, `second` (host IP strings) and `port` (integer). Reserve that port and
the next four. On the trainer set `R3_MASTER_BIN`, optional `MASTER_PYTHONHOME`
and a fresh absolute `PRL_ROLLOUT_PATCH_DIR`. Set `PYTHONPATH` to the prepared
runtime as above. Concurrently run the benchmark on the corresponding hosts,
using one role per host.

```bash
python "$EXPERIMENT/training/bench_rollout_failover.py" "$ROOT" "$ROLE"
```

Use `trainer`, `first` and `second` for `ROLE`. Check the three exits and
`ROOT/result.json`. The two intentional exits only affect test server children.
Full GPU vLLM generation, host power loss, model-scale patch throughput and
trainer-side service failure were outside this test.

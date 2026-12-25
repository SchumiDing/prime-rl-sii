# Recover a trainer group or a policy transfer independently

Start with [durable replay](RECOVERY.md) and the [independent replica deployment](ROLLOUT_HA.md).
For a proposed protocol that also restores unfinished sandbox sessions and trace prefixes, see [rollout replay](ROLLOUT_REPLAY.md).

Run [prepare.sh](prepare.sh) for all roles. It applies the
[training and vLLM integration](patches/mooncake-live-recovery.patch).
The two features below are opt-in and can run together.

| Failure | What stays live | How work resumes |
| --- | --- | --- |
| Trainer rank exits with an error | Orchestrator, env workers, master, gateway, external vLLM replicas and weight relays | A new single-host trainer group loads the newest committed DCP and consumes retained batches in order |
| A forwarding replica disappears | Other replicas, trainer and receiver | Retry the affected chunk at another eligible source |
| Receiving process exits | Other sites and the receiver's local disk | Start a replacement with the same cache and site ID. Recheck saved chunks and pull missing bytes |
| Local patch rotates during transfer setup | The ordinary committed chain | TP leader retries from the anchor and the original deltas |

## Trainer recovery

Export these variables on the single-host RL launcher alongside the variables in
[the rollout setup](ROLLOUT_HA.md#start-a-run). Keep the same shared output directory,
run name, model revision and role configuration across attempts.

```bash
export PRL_R3_CONFIG=/private/job/replay.json
export PRL_TRAINER_RESTARTS=2
export PRL_TRAINER_PREFETCH_STEPS=2
unset PRL_SYNC_RECEIPTS
uv run rl @ my-run.toml
```

The [supervisor](../../../src/prime_rl/transports/r3p2p/trainer_recovery.py)
wraps only the trainer command. A retry creates a fresh torchrun rendezvous
and increments `PRL_TRAINER_ATTEMPT`. Rank zero acquires an exclusive run lock.
Normal completion and supervisor shutdown end the loop. A failed group consumes
one retry. Exhaustion returns the failure to the launcher. The default restart
budget is zero, which keeps the existing ZMQ transport.

Use retained batches, durable payloads with an offload path, periodic DCP saves
and sparse filesystem pull. Set the same recovery variables for both roles.
The launcher rejects conflicting per-role overrides. Keep the master, gateway,
environment sessions, replay stores, weight source and orchestrator outside the
trainer group. The supervisor covers a process failure while the host remains
available. Platform allocation loss, multi-host trainer membership changes,
hung collectives without a timeout, and loss of the master or GPFS require
separate recovery. A planned pause still uses the existing pause protocol.

### What commits a step

1. The orchestrator writes the curriculum cursor and fsyncs it. The sender
   writes and fsyncs the encoded `StepBatch`, then renames it to `batch.bin`.
   The batch contains references. Bulk tensors remain in durable replay.
2. Every rank reads the published log using the existing receiver and prefetcher.
   The producer can commit step `s` when the latest finished policy is at least
   `max(0, s - prefetch_steps, batch.min_version)`. With policy 3 and a two-step
   window it can publish 4 and 5. Step 6 waits for policy 4 or newer. The
   dispatch gate also respects staleness and strict on-policy mode.
3. A fetch can free registered memory. Store deletion waits for the trainer's
   checkpoint commit. The trainer waits for DCP completion, sends durable ACKs
   and synchronizes all ranks before rank zero prunes the log through that step.
4. A retry skips DCP directories missing `trainer/.metadata`. It checks that
   retained batches form a continuous suffix with matching cursors covering
   all newer published policies. A gap fails recovery. After loading a completed
   checkpoint the trainer resends any outstanding store ACKs before pruning.
   Before the first DCP, replay starts with the initial weights and batch 1.
5. The trainer skips publishing policy versions already visible to inference.
   Its first new broadcast establishes an anchor. The CPU patch writer can
   then resume accumulating deltas. Deterministic replay requires deterministic
   training kernels and restored RNG state. The CPU equality check below does
   not establish GPU determinism.

## Policy transfer

Run a [weight relay](../../../src/prime_rl/transports/r3p2p/weight_relay.py)
on the trainer host and on every independent rollout host. Use one private
registry and one random key per run. All hosts must see the same absolute
broadcast and checkpoint directories, registry and key. Keep the network
private. HMAC authenticates control messages and manifests. The data channel
does not encrypt model bytes. Restrict directory and file access to the job.

Create the key once in a new run directory. Keep it across restarts.

```bash
umask 077
mkdir -p /gpfs/experiments/rl-17/relay
( set -C; head -c 32 /dev/urandom > /gpfs/experiments/rl-17/relay/key )
```

Example `/private/job/relay.json` for two independent rollout hosts

```json
{
  "source": "trainer",
  "registry": "/gpfs/experiments/rl-17/relay/registry",
  "secret_file": "/gpfs/experiments/rl-17/relay/key",
  "broadcast_dir": "/gpfs/experiments/rl-17/broadcasts",
  "checkpoint_dir": "/gpfs/experiments/rl-17/checkpoints",
  "patch_dir": "/local/rl-17/weights",
  "chunk_bytes": 8388608,
  "workers": 4,
  "cache_grace_s": 1800,
  "ranks": {
    "trainer": {"cache": "/local/rl-17/source", "capacity": 134217728},
    "near": {"cache": "/local/rl-17/near", "capacity": 134217728},
    "far": {"cache": "/local/rl-17/far", "capacity": 134217728}
  },
  "links": [
    {"src": "trainer", "dst": "near", "latency_ms": 0.2, "mib_s": 3000},
    {"src": "trainer", "dst": "far", "latency_ms": 10, "mib_s": 300},
    {"src": "near", "dst": "far", "latency_ms": 3, "mib_s": 900}
  ]
}
```

On each host, set `SITE` to its configured ID and `LOCAL_IP` to the current
reachable private address. Keep the source alive across trainer retries.

```bash
uv run python -m prime_rl.transports.r3p2p.weight_relay /private/job/relay.json "$SITE" "$LOCAL_IP"
```

On each rollout host, start the independent inference process with its local site ID.

```bash
export PRL_WEIGHT_RELAY_CONFIG=/private/job/relay.json
export PRL_WEIGHT_RELAY_SITE="$SITE"
uv run inference @ replica.toml
```

- Every TP worker in a replica must see the same local cache path. Keep
  `patch_dir` equal to `PRL_ROLLOUT_PATCH_DIR` and on the same filesystem as
  the source cache. The source pins the selected local patch with hard links
  and streams it directly. Omit `patch_dir` to retain on-demand GPFS export.
  Ordinary broadcasts and DCP anchors still use shared storage at the source.
- Each site registers a fresh endpoint and epoch. Only complete replicas
  advertising the current epoch may forward an artifact. The trainer builds
  the signed manifest on first demand after commit. Each receiver chooses
  the earliest estimated arrival for the next chunk using directed link latency,
  queue delay, bandwidth, local reservations and a failure cooldown. A failed
  read or checksum mismatch retries another source. An empty source set fails
  the pull, leaving verified chunks on disk for a later retry. There is no
  all-replica barrier or global CP-SAT solve in this online path.
- `capacity` and optional `occupied` are bytes. Workers are capped at
  `floor((capacity - occupied) / (2 * chunk_bytes))` for simultaneous sends
  and receives. Allow extra memory for CPU file I/O. TCP is the default.
  For an RDMA link, add `"peer_protocols": {"near": "rdma"}` on the trainer
  and the reciprocal setting on `near`. Both hosts need working RDMA.
  An ambiguous native transfer keeps its buffer registered to guard against
  late writes. Repeated ambiguous failures can require replacing that relay.
- The receiver verifies SHA-256, journals completed chunk indices, fsyncs
  files and atomically publishes the directory. On restart it rechecks the
  saved bytes, including completed caches. A new process can reuse the local
  disk. Loss of that disk requires a new download. An on-demand sweep retires
  cached directories after upstream deletion and the grace period. Allow
  enough local disk for active versions, accumulated patches and grace time.
- The engine can download an adjacent committed delta while serving. TP rank
  zero localizes the update plan before sharing it. The existing engine checks
  the resulting weights before advertising the new policy. Boot model files
  must already be accessible on each host.

## CPU fault injection

[Recorded results](training/live-recovery-results.json) cover two CPU machines.
The source and forwarding process shared one machine. The receiving process used
the other machine. For trainer recovery the publisher ran on one machine and both
Gloo ranks ran on the other. Two runs of each scenario produced identical hashes
and byte counts.

| Injection | Observed |
| --- | --- |
| Relay process exits after three 128 KiB chunks | 393,216 bytes received from the relay and 1,686,989 bytes from the source, totaling 2,080,205 bytes |
| Receiver exits after five chunks | 655,360 bytes reused and 1,423,946 bytes transferred after restart, totaling 2,079,306 bytes |
| Cumulative patch versus two sequential BF16 updates | Matching weight SHA-256, with the patch served from local disk |
| Trainer rank zero exits after step 3 and leaves an incomplete checkpoint | Both ranks recover at step 2, replay 3 and commit step 6. The same publisher wrote batches 4 and 5 before restoration. Final weights and AdamW moments and step match uninterrupted training |

[Trainer test](training/bench_trainer_restart.py) uses real batch interfaces,
torchrun, Gloo, AdamW and DCP with synthetic references and a small CPU tensor.
Use a fresh shared directory for `ROOT`. Run once per role, concurrently,
setting `ROLE` to `publisher` and `trainer` respectively.

```bash
python bench_trainer_restart.py "$ROLE" "$ROOT"
```

[Relay test](training/bench_live_relay.py) uses native Mooncake TCP and the
sparse codec. It supplies a DCP commit marker for the fixture. Place
`bench_rollout_failover.py` beside the test. Use a separate fresh shared
`ROOT` with `config.json` based on the example. Name the three sites
`source`, `relay` and `target`, adding each site's private `ip` to its rank.
Use one worker, 131072-byte chunks, 4194304-byte capacity and new private
cache directories. Set `patch_dir` to the source cache's `weights` subdirectory.
Use `ROOT/broadcasts` and `ROOT/checkpoints` for the matching roots. Set
the three link rates to 1000, 400 and 3000 MiB/s respectively with 0.1 ms
latency. Launch the three roles `source`, `relay` and `controller` concurrently.

```bash
python bench_live_relay.py "$ROOT" "$ROLE"
```

Expect the relay to exit 42, its interrupted receiver to exit 43 and the first
trainer rank zero to exit 73. Check `verified.json` and `recovered.json` plus the
remaining role exits. These tests do not measure full RL throughput, GPU vLLM
updates, RDMA fault recovery or physical host loss.

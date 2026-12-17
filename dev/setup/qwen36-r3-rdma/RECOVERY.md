# Recovering Mooncake replay after a restart

Run [prepare.sh](prepare.sh) to assemble the training runtime. It applies
[the recovery integration](patches/mooncake-recovery.patch) to the trainer,
orchestrator and env worker pool and copies [the transport](../../../src/prime_rl/transports/r3p2p/durable.py).
The feature is opt-in. It uses the Prime-RL Mooncake Transfer Engine client and
the placement service embedded in [Mooncake Master](master/README.md).
The upstream Store allocator and its eviction policy are unchanged.

## Enable for a run

Use a private, **run-specific** GPFS directory. Mount it at the same absolute
path on all writers, readers and relays. Keep the run's output directory on
persistent storage too. Merge these fields into each role's existing
`PRL_R3_CONFIG` JSON, retaining its own site, links, CP layout, peers and master.

```json
{
  "offload_path": "/gpfs/experiments/rl-17/replay",
  "offload_rank": "rollout-0",
  "offload_on_evict": false,
  "restore_workers": 4,
  "restore_timeout_s": 1800,
  "offload_read_mib_s": 120,
  "offload_latency_ms": 8,
  "offload_staging_mib": 32
}
```

Use a different stable ID for each producing replica. The launcher can derive
it from the source and replica address filename. Standalone stores default to
the site ID. A per-rank file lock rejects a second owner. Environment overrides
are `PRL_R3_OFFLOAD_PATH` and `PRL_R3_OFFLOAD_RANK`. Avoid setting the same
rank override for multiple producers. On restart reuse the same directory,
rank IDs and run name. IP addresses and Transfer Engine sessions may change.

Enable the following settings in the RL config. The Qwen smoke launcher
[run.sh](run.sh) enables retention when a path is set, defaults to a checkpoint
every five steps (`PRL_R3_CHECKPOINT_INTERVAL`) and keeps checkpoints on shared
storage. It creates a fresh run. Use the regular prepared RL launcher for
pause and resume.

```toml
[rollout_transport]
retain = true

[ckpt]
interval = 5

[weight_broadcast]
type = "filesystem"
```

For a planned pause, follow the existing trainer-first pause protocol and
wait for both components to commit the same step. For a full restart, start
a fresh placement master and relays before the producers. Run the same
`uv run rl @ my-run.toml --run.name rl-17 --resume` with the original output
directory and a consistent config. Use the latest checkpoint. Rolling back to
a checkpoint older than the deletion watermark may require data already
reclaimed. Trainer-only recovery can reuse live stores. A master loss requires
a coordinated restart of the registered pools. There is no live lease migration.

## When bytes can be reclaimed

| Event | Registered memory | Shared disk |
| --- | --- | --- |
| Producer finishes a put or a scoring update | Admit eligible frames in publication order | Sync encoded bytes, then atomically publish the checksummed index |
| Trainer requests a descriptor | Seal the sample against replacement and discard | Keep the immutable generation |
| All CP, PP and DP reads complete | Release registrations and promote waiting frames | Persist the fetch step before freeing RAM |
| Optimizer step and world barrier finish | No pins required | Persist the trainer ACK, keep the sample replayable |
| Trainer checkpoint has finished writing | No pins required | Persist the committed watermark, then unlink covered ACKed samples |

Unshipped samples can be explicitly discarded before their first descriptor.
A failed read withholds the ACK. A duplicate notification for the same step
is safe. A conflicting step is rejected. The disk copy survives process exit
even if no shutdown hook runs. One immutable object holds all encoded frames
of a sample, including top-p, R3, training columns and trace tensors. The
index holds offsets and SHA-256 digests. A reader verifies the full disk
frame before returning a slice. A corrupt or truncated object fails closed.

The sender also saves a curriculum snapshot before it publishes a retained
step. Same-run resume keeps these batches. The trainer replays the contiguous
published suffix, while the orchestrator restores the last shipped cursor and
continues at the following step. Unpublished batches do not advance it.
This covers shipped samples. Continuing open environment sessions separately
requires the framework's rollout checkpoint support where available.

## Segment placement

Each producer admits the oldest outstanding samples first. The master
accounts for segment and site limits across producers. There is no global
ordering across independent producer queues. A publisher reserves a bounded
sender slot for relay pulls. Each frame can live at the source, on one
eligible relay, or solely on GPFS. A remotely staged frame consumes no
permanent source slot. The controller filters out segments without room
before comparing predicted completion times.

For a frame of size B, the disk estimate is the configured latency plus
B divided by the configured read rate. A resident option pays for the
writer-to-segment and segment-to-consumer transfers, including queued link
time. Local legs cost zero. The synchronous disk write is common to all
choices. Configure the estimates using local measurements. Disk capacity is
treated as unbounded in the planner. A real write or sync failure cannot
complete publication. Reserve enough sender space for the largest frame
that should be eligible for relay placement.

Each producer scans its own index with CPU workers. It reserves frames in
the saved order and rebuilds independent registrations in parallel. A
trained sample awaiting checkpoint commit remains disk-only. Retained URLs
resolve through a persistent rank mapping to the new HTTP server. No
process address is reused as a recovery pointer.

## Four-host CPU reproduction

Use the prepared runtime and its dependencies on four hosts on a trusted
network. Create an empty shared directory and a private per-test secret once.

```bash
umask 077
mkdir "$ROOT"
head -c 32 /dev/urandom > "$ROOT/secret"
printf '{"near":"%s","far":"%s","source":"%s","train":"%s"}\n' \
  "$NEAR_IP" "$FAR_IP" "$SOURCE_IP" "$TRAIN_IP" > "$ROOT/hosts.json"
```

Start [bench_recovery.py](bench_recovery.py) concurrently, once per host.
Set `ROLE` to the corresponding key, `EXPERIMENT` to this directory and
`ROOT` to the same absolute path everywhere. On the near host export
`R3_MASTER_BIN` pointing to the patched master with its shared libraries
available. Leaving it unset uses the Python controller for development.
Allow the test ports 25220–25253 and dynamic Mooncake and HTTP ports.

```bash
cd "$PREPARED_RUNTIME"
export PYTHONPATH="$PWD/src:$PWD/packages/prime-rl-configs/src:${PYTHONPATH:-}"
uv run --no-sync python "$EXPERIMENT/bench_recovery.py" "$ROOT" "$ROLE"
```

[Measured results](recovery-results.json) cover three deterministic 65,536-token
samples, CP4 × PP2 with eight concurrent logical readers, TCP and a real
patched Master. Each generation starts fresh processes. The source compares
the full decoded sample to regenerated data. Readers compare the rank-local
slices and training columns. Notifications use the production DataLoader
methods with simulated optimizer and checkpoint boundaries. This is a
recovery correctness test. The timings exclude Python imports, master
startup, trainer computation and model checkpoint I/O.

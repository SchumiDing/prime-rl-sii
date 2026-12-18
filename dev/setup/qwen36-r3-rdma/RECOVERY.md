# Recovering Mooncake replay after a restart

See [Live rollout failover](ROLLOUT_HA.md) to keep the trainer running when an independent inference host leaves.
See [independent trainer recovery](LIVE_RECOVERY.md) for automatic single-host trainer group restarts.

Run [prepare.sh](prepare.sh) to assemble the training runtime. It applies
[the recovery integration](patches/mooncake-recovery.patch) to the trainer,
orchestrator and env worker pool and copies [the transport](../../../src/prime_rl/transports/r3p2p/durable.py).
The feature is opt-in. It uses the Prime-RL Mooncake Transfer Engine client and
the placement service embedded in [Mooncake Master](master/README.md).
The upstream Store allocator and its eviction policy are unchanged.

## Enable for a run

Use a private, **run-specific** GPFS directory. Mount it at the same absolute
path on all writers, readers and relays. Keep the run's output directory on
persistent storage too. For producer-local HDD, also see
[the local disk settings](#producer-local-hdd). Merge these fields into each role's existing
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
is safe. A conflicting step is rejected. On persistent storage the disk copy survives process exit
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

Each producer protects its oldest pending sample. The master
accounts for segment and site limits across producers. There is no global
ordering across independent producer queues. A publisher reserves a bounded
sender slot for relay pulls. Each frame can live at the source, on one
eligible relay, or solely on disk. A remotely staged frame consumes no
permanent source slot. The controller checks remote capacity and prices
any pins that would need to be dropped to make room at the producer.

For a frame of size B, the disk estimate is the configured latency plus
B divided by the configured read rate. A resident option pays for the
writer-to-segment and segment-to-consumer transfers, including queued link
time. Same-site network legs cost zero. The synchronous disk write is common to all
choices. Configure the estimates using local measurements. Disk capacity is
treated as unbounded in the planner. A real write or sync failure cannot
complete publication. Reserve enough sender space for the largest frame
that should be eligible for relay placement.

Each producer scans its own index with CPU workers. It reserves frames in
the saved order and rebuilds independent registrations in parallel. A
trained sample awaiting checkpoint commit remains disk-only. Retained URLs
resolve through a persistent rank mapping to the new HTTP server. No
process address is reused as a recovery pointer.

### Producer-local HDD

For a producer with a persistent private disk, keep the shared
`offload_path` for the rank index, endpoint aliases, ownership lock and
commit watermark. Add these fields to the JSON above. The producer uses
`offload_local_path` for encoded objects. The trainer only needs the shared
metadata and the same secret. Use a private, randomly generated per-run
secret of at least 32 bytes on every participating host.

```json
{
  "offload_local_path": "/mnt/hdd/rl-17",
  "secret_file": "/gpfs/experiments/rl-17/mooncake.key",
  "offload_staging_mib": 32,
  "offload_read_mib_s": 120,
  "offload_latency_ms": 8
}
```

The environment overrides are `PRL_R3_OFFLOAD_LOCAL_PATH` and
`PRL_R3_SECRET_FILE`. With the smoke launcher's generated configuration,
set both offload paths on both roles. The launcher provisions a private
key by default. Standalone configurations must supply their own secret.
Configure a directed link from the producer to each consumer site. A
trained sample can need that direct path after every RAM copy is gone.

On restart, reattach the original disk to its producer rank. A missing
object stops recovery. Shared metadata alone cannot recover a lost disk.
Keep the default shared GPFS mode when a replacement host may lose access
to the original disk. Do not toggle storage modes within a run.

The producer verifies requests against the published object generation
and frame index. The trainer pulls the encoded frame with Mooncake and
checks SHA-256 even for partial reads. Disk pulls and relay sends share
a sender slot, deducted from both segment and site capacity. Oversized
HDD frames cross the link in pieces. A pin survives an ambiguous transfer
until the process is replaced.

### When freeing memory is worthwhile

For each incoming frame, the master compares the following estimates.

| Placement | Estimated cost |
| --- | --- |
| Free local RAM | Transfer from the producer to the trainer |
| Remote RAM | Transfer to an eligible relay, then from that relay to the trainer |
| Local HDD only | Queued HDD read, then transfer from producer to trainer |
| Shared GPFS only | Read by the trainer |
| Reclaim local RAM | Local placement plus the sum of the displaced frames' extra read time |

The extra time for a victim is the positive part of its disk-read delivery
time minus its delivery time from RAM. Every candidate already has a synced
copy. Dropping a pin adds no HDD write. Disk space is unlimited in the
model. Disk service time uses configured latency and encoded bytes divided
by bandwidth. Local HDD reads queue within a placement request. The model
does not measure live disk queues or seek locality.

Only the owning producer offers unclaimed local frames. It protects the
oldest live sample and every published descriptor. The master sorts up to
4,096 offered frames by added read time per byte and tries to cover the
shortfall. Reclamation requires a strict cost improvement. On a tie it
retains existing pins. This is a bounded greedy policy. Recovery and
promotion fill available slots in sample order without further displacement.
The controller updates old and new reservations under the same lock.

In the [placement tests](../../../tests/unit/transports/test_r3p2p_master.py),
a 512 KiB arrival would displace 256 KiB from a 1 MiB segment. For a
100 MiB/s HDD with 1 ms latency and 10,000 MiB/s links, a 2 ms first hop
selects the relay. With a 30 ms first hop the old frame moves to disk-only
and the new one stays local. These are deterministic cost inputs.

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

For the [four-host local disk run](recovery-local-hdd.json), also set
`PRL_R3_OFFLOAD_LOCAL_PATH` to a fresh node-local directory on all roles
before launching the same benchmark. Only the producer stores payloads
there. The experiment used the development host's local filesystem and
modeled HDD parameters of 20 MiB/s and 12 ms. It verifies data integrity
and placement. The timings do not measure physical spinning-disk speed.

The first sample had 5 source, 2 near, 2 far and 7 disk-only R3 frames.
Across all replay fields 3,441,517 of 6,366,419 bytes came from the local
disk through Mooncake. After the ACK and before checkpoint commit, all
16 R3 frames and all 6,366,419 bytes came from the producer's disk. The
HDD counter is a subset of network traffic. Do not add it to source bytes.

## Training recovery on two four-GPU hosts

[The GPU run](training/recovery_gpu.py) used two different hosts with four
H100 80 GB GPUs each. One producer on rank 0 published three synthetic
32,768-token samples through StoreWriter. Rank 4 hosted the relay. Eight
trainer ranks used the prepared DataLoader, its prefetcher and the retained
batch log. CP8 selected two of the 16 equal R3 frames per rank. The 4 MiB
source reserved 1 MiB for staging and the relay had 2 MiB. Each sample
spanned source RAM, remote RAM and GPFS. The writer persisted all frames
before exposing a sample, including the RAM-resident frames.

The loss consumes 40 layers of top-8 expert IDs through an embedding bag,
BF16 encoder states, ragged top-p support (8–24 candidates), candidate
logits and rollout training columns. A compact FSDP2 network and the
Prime-RL LM head compute a clipped policy loss and an auxiliary loss.
AdamW updates the network. PyTorch Distributed Checkpoint (DCP) saves
and restores both model and optimizer shards.

| Phase | Training and recovery boundary | Step 2 R3 frames in source / relay / GPFS only | Pending samples at exit |
|---|---|---|---|
| 0 | Continuous steps 1–3, checkpoints at 1 and 3 | 4 / 3 / 9 | None |
| 1 | Save step 1, fetch step 2, exit before backward | 4 / 3 / 9 | 2 and 3 |
| 2 | Restore step 1, train and ACK step 2, exit before saving it | 4 / 3 / 9 | 2 and 3 |
| 3 | Restore step 1 again, replay step 2, train and commit step 3 | 0 / 0 / 16 | None |

Each phase used fresh processes and a new native Master epoch. Both
recoveries used the original published step 2 reference. The producer
also decoded each remaining full sample and checked it against the
deterministic input. After fetching step 2 the next sample occupied
the freed memory. After its ACK, step 2 stayed on disk until the step 3
checkpoint covered it.

[Results](training/recovery-h100.json) show 40/40 rank input comparisons
and 32/32 rank model and AdamW comparisons matched the control byte for
byte. These are five fetches and four updates across eight ranks. The
maximum absolute loss difference was zero. The reader counted 19,428,343
encoded bytes across all fields and ranks for step 2 in both placements.
The final watermark was 3 in both branches. Sample objects, index entries,
retained batches and charged segment bytes were all zero. Each published
digest hashes the eight binary SHA-256 digests in rank order.

Producer initialization took 107.2 ms after the fetch and 91.3 ms after
the ACK. These single observations exclude Master startup, DCP loading,
interpreter startup and the verification reads. Process exits occur at
controlled boundaries. This checks recovery correctness on synthetic
inputs with real updates. Full Qwen training, orchestrator restart, power
loss and RDMA recovery remain untested. The hosts could not establish an
RDMA connection, so Mooncake and inter-host NCCL used TCP. The test
runtime omitted eager model registry imports because the image's optional
FlashAttention 4 and CUTLASS versions were incompatible. The test uses
no attention layers.

### Reproduce the GPU run

Use a fresh private shared directory for `ROOT` and the prepared runtime
on both hosts. Set `NODE` to 0 or 1, `LEADER` to host 0's reachable address,
`PRL_NODE_IP` to the local reachable address and `EXPERIMENT` to this
directory. Set `MC_MASTER_HOME` to a bundle containing the
[patched mooncake_master](master/README.md) at its root and the matching
shared libraries and embedded Python standard library under `lib/`.
Use a compatible training environment on both hosts. Run the following
loop concurrently, once per host. Keep the same `ROOT` across phases.

```bash
set -eu
umask 077
cd "$PREPARED_RUNTIME"
export PYTHONPATH="$PWD/src:$PWD/packages/prime-rl-configs/src:${PYTHONPATH:-}"
export MC_FORCE_TCP=1 NCCL_IB_DISABLE=1 NCCL_NET=Socket CUDA_DEVICE_MAX_CONNECTIONS=1
for phase in 0 1 2 3; do
  uv run --no-sync torchrun --nnodes=2 --nproc-per-node=4 --node-rank="$NODE" \
    --master-addr="$LEADER" --master-port=$((23080 + phase)) --max-restarts=0 \
    "$EXPERIMENT/training/recovery_gpu.py" "$ROOT" "$phase" --port $((24790 + 6 * phase))
done
```

After both loops exit successfully, run the verifier on either host.

```bash
uv run --no-sync python "$EXPERIMENT/training/summarize_recovery.py" "$ROOT"
```

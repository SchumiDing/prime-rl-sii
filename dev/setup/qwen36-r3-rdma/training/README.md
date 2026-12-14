# Three-host H200 measurements

For a direct comparison, see [port isolation and NCCL priority on the same three hosts](FACTORIAL.md).

See the [seven-plus-one measurements](RAILS.md) for measured training costs, per-port traffic and replay E2E.
See the [NCCL and RoCE priority follow-up](PRIORITY.md) for fixed-volume and replay comparisons, including the measured port traffic class.

[Results by run](results.json) include the exact parameters, medians, individual E2E samples and three exit codes. Times use seconds unless labeled otherwise. [Configuration](../MOONCAKE.md#training-communication-and-stable-rdma-registrations) covers the trainer, publisher, relay and weights.

Two nodes each ran eight FSDP ranks. The third served host memory via Mooncake RDMA. The scheduler allocated 24 H200s. Only 16 participated in training. We used PyTorch 2.13.0+cu130, NCCL 2.29.7, Mooncake Transfer Engine 0.3.14, RoCE GID 3 and 400 Gb/s links. All three nodes were in one facility.

## Replay used in the loss

Run 19 uses the patched native Master, a 4 GiB pre-registered source pool, a 16 GiB trainer site budget and one direct path. Each of three repetitions consumes four 524,288-token documents in four optimizer steps per mode. The producer and two-deep reader prefetch overlap. E2E runs on the publisher clock from the first Writer.put to notification of the final synchronized SGD step. It includes publication, metadata exchange, RDMA reads, decoding, CPU checks of auxiliary fields, H2D, forward, backward and optimization. Generation of synthetic inputs, initial registration, model construction, final route hashing, release and weight broadcast are outside the interval. The write column overlaps the rest of the interval.

| Mode | E2E | Write | Aggregate RDMA reads (GiB) |
|---|---:|---:|---:|
| All ranks fetch whole documents | 5.184 | 0.578 | 32.85 |
| Uncut with exact R3 subranges | 2.136 | 0.656 | 23.47 |
| 2N, all ranks fetch all R3 | 1.974 | 0.585 | 11.96 |
| 2N, rank 0 reads R3 and scatters via NCCL | 1.678 | 0.680 | 2.58 |
| 2N, local reads | **0.975** | 0.718 | 2.58 |
| 4N | 1.020 | 0.750 | 2.58 |
| 8N | 1.097 | 0.820 | 2.58 |
| 16N | 1.330 | 0.811 | 2.58 |
| 4N plus Zstd, four workers | 3.001 | 2.636 | 1.20 |

Here N=16. The writer partitions each document by token position with no rank assignment. The reader uses contiguous packed slices. In the last seven rows the auxiliary fields use rank-local reads. The leader baseline models a full R3 read followed by GPU scatter. Its extra NCCL bytes are excluded from RDMA read counts. Removing that scatter reduced E2E by 41.9% at equal Mooncake bytes. Beyond 2N, finer divisions increased work without saving bytes on aligned inputs. Zstd saved 53.5% of the 4N bytes and increased E2E 2.94×. Results depend on entropy, CPU and network speed.

Real Writer, Reader, TokenSupport and FusedOutputLinear calls feed a compact training workload. R3 is uint8 [tokens,40,8] with a random first expert and seven successive distinct experts modulo 256. All routes index a trainable embedding bag. BF16 encoder features have width 256. Ragged top-p support has 8–24 candidates with the sampled label, and candidate logits enter an auxiliary loss. Eight FSDP blocks with BF16 compute use LayerNorm, 2048→4096→2048 linear layers and SiLU. The frozen 2048-way head evaluates a clipped policy objective. The model is reset per case. Rank-wise SHA-256 and each step's loss matched across all timed modes (maximum absolute difference 0). The fixture sends descriptors via TCPStore. It exercises CP-style slicing and real updates with a synthetic model and inputs. It does not run full Qwen attention, the RL scheduler, a rollout engine or the separate 512-document CPU experiment.

## Registration and placement

Runs 14–17 use eight 128K documents per timed case. The earlier harness hashes R3 on CPU inside the timer. Compare these runs with one another. The patched Master has a single source and a single trainer site here. Its final active reservations and used bytes were zero in every completed Master run.

| Source and metadata | Full | 2N | 4N | Zstd 4N |
|---|---:|---:|---:|---:|
| Dynamic registrations | 2.653 | 0.986 | 0.992 | 1.539 |
| Pre-registered 2 GiB | 2.384 | 0.662 | 0.657 | 1.316 |
| Same pool with Master | 2.461 | 0.743 | 0.768 | 1.392 |

Run 14 completed with 477 remote-access error log entries during dynamic reuse. These entries were recovered during the run. Disabling metadata caching in run 15 removed those observed errors and raised 4N to 13.865 s. With stable registrations we observed no such entries in the inspected job log pages. The same-room test measures the overhead of centralized accounting. It cannot establish a WAN placement speedup.

## Competition for the NIC

Runs 18 and 13 train 26 steps on 2048×2048 synthetic features with the same eight-block FSDP backbone. Separate CPU processes repeatedly read 10 MiB rank slices of a 512K R3 fixture with CRC checks. These background reads do not enter the loss. Continuous pressure runs until the trainer finishes, so faster training can mean fewer transferred bytes. Fixed trials require 286 reads per rank (44.6875 GiB total) and end only when both tasks finish. Durations are slowest-rank times. The P95 column is the median across repetitions of the within-run 95th percentile of per-step rank maxima.

| Training setting | Continuous ms/step | P95 ms | RDMA GB/s | Fixed E2E |
|---|---:|---:|---:|---:|
| Solo | 43.96 | 45.09 | 0 | — |
| Shared HCA, explicit TC0 | 80.75 | 87.51 | 48.99 | 1.638 |
| Shared, TC0 high stream | 80.16 | 84.87 | 48.99 | 1.647 |
| Shared, platform TC186 | 78.33 | 85.41 | 48.98 | 1.653 |
| Shared, TC186 high stream | 80.07 | 84.71 | 48.98 | 1.646 |
| Shared, TC0 with 55% read pacing | 58.85 | 63.14 | 26.96 | 1.781 |
| Separate HCAs, TC186 | 44.00 | 45.03 | 49.01 | 1.145 |

The result key `default` means explicit TC0. The site supplied TC186, named `tc` here. Mooncake requested TC0. We did not verify switch queue mappings. Groups use explicit NCCL options, warmed independently and reused across timed steps. The shared test uses six repetitions and the separate test four, with alternating order. On this hardware isolating Mooncake on mlx5_1 from training on mlx5_0 cut fixed E2E by 30.7% at TC186. Limiting reads reduced training stalls but extended fixed E2E. Runs 23 and 24 repeat short controls with source port counters, which include unrelated host traffic and protocol overhead. The source sent 940.34 GB via mlx5_0 in run 23 and 721.75 GB via mlx5_1 in run 24. The opposite port reported zero in each case.

For the actual 512K replay workload, the separate-HCA run 21 measured 1.623 s for leader scatter, 0.896 s for 2N and 0.910 s for 4N. These are independent runs with natural variability. Run 22 alternated normal and high-priority NCCL groups on a shared HCA at TC186 using eight 512K documents per mode, six pairs, 2N. E2E was 1.5119 vs 1.5125 s. There is no consistent stream priority gain here.

## Updated weights

Run 21 gathered the final FSDP parameters, converted them to BF16 and included the frozen head in a 278,209,069-byte artifact. All three SHA-256 digests matched. After training the two other hosts acted as recipients. Each ArtifactPeer had 32 MiB of registered staging, with local files outside this budget. Export precedes the timer. Four alternating repetitions follow warmup. Source-side E2E includes inventory, local I/O, transfer and both verified receipts through commit.

| Network | Naive concurrent direct | Planned | Selected edges |
|---|---:|---:|---|
| Same facility | 0.696 | 0.707 | Direct to both |
| 25 ms added per READ on trainer→other | 0.918 | 0.721 | Trainer→fast→other |

The latter saved 21.5% with a synthetic delay on one edge. The receiver slept before each direct READ. No driver or fabric settings changed. This broadcast uses the local bounded router. The native Master is involved in the earlier replay phase. Run 20 failed during broadcast because the harness pre-created the receive directory. Run 21 used a fresh target directory per version. Run 20 is excluded from the measurements.

## Reproduce

Use a new private shared working directory on a trusted three-host network. Pick a run ID from results.json, e.g. 19. Install the versions above with NumPy, msgspec, pyzstd and the model layer dependencies. Supply the [custom Master](../master/README.md) for runs with `master=true`. Set MC_MASTER_HOME to a directory containing mooncake_master and its lib/ dependencies. The embedded interpreter must be able to import the placement module. The example copies the exact repository modules to keep the benchmark independent of trainer and inference registries.

```bash
# From the repository root, once. WORK must be an absolute path on shared storage.
T=dev/setup/qwen36-r3-rdma/training
mkdir -m 700 "$WORK"
cp "$T"/*.py "$T/results.json" "$WORK"
(
  cd src
  cp --parents prime_rl/transports/r3p2p/*.py prime_rl/transports/batch/{__init__,types}.py \
    prime_rl/trainer/models/layers/{lm_head,fp32_linear}.py \
    prime_rl/trainer/models/kernels/segment_reduce.py prime_rl/utils/logger.py "$WORK/"
)
cd "$WORK"
# Provide three routable IPs via HOST0, HOST1, HOST2.
python3 - <<'PY'
import json, os, pathlib
params = json.loads(pathlib.Path("results.json").read_text())["19"]["params"]
params["hosts"] = [os.environ[f"HOST{i}"] for i in range(3)]
pathlib.Path("params-19.json").write_text(json.dumps(params))
PY
```

Set the appropriate devices, port and GID for the local fabric. The harness assumes mlx5_0 port 1 and GID 3 unless overridden in the launch code. Use a unique work directory per invocation. Allow the distributed rendezvous, TCPStore, Master and ephemeral peer ports between hosts. Run the following concurrently on hosts 0, 1 and 2 with NODE set accordingly. Logs go to the job console.

```bash
cd "$WORK"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 bench.py "$NODE" 19
# Once, after all three processes have returned success
python3 summarize.py . 19
```

For replay the initial 160 MiB R3 fixture stays pinned in addition to the timed samples. Increase capacity_mib when increasing the document count or width. The summarizer accepts multiple run IDs and checks paired receipts, rank digests, counts, Master accounting and optional driver exit receipts. It only emits metrics. Keep the control directory private and exclude it from published results.

## Priority sweep

Each process reads its FIFO and Mooncake traffic class during initialization. Use a fresh launch for every pair. In params-<run>.json, `training_fifo_tc` selects NCCL control TC, `trace_tc` selects Mooncake TC and `tc` sets the nonzero NCCL bulk TC. The harness clears the bulk TC and SL environment overrides during the interference test so each communicator can select its own class. The replay test keeps the chosen bulk TC across groups. Both tests disable forced high priority globally, then set the requested stream priority on the test groups. The three qos-*.json receipts describe the requested environment. Switch and NIC mappings must be established separately.

For the fixed-byte test, `"fixed_pacing_pct": [65, 75, 85]` adds three high-stream, nonzero training TC cases using the indicated percentages of the fixture's measured standalone read bandwidth. The limiter operates per reader. Compare against `fixed/both` in the same launch. For replay, use `"compare_streams": true` and keep the documents, model and publication settings fixed.

### Host startup and priority counters

Each launcher writes an arrival marker in the run directory. All three markers must be present before process groups, the Master and per-reader readiness timers start. Set `arrival_timeout_s` to change the 900 s host wait. Use a fresh directory or run number so an earlier marker cannot satisfy the barrier.

To include Linux Mellanox per-priority counters copy `port-priority.c` into the shared working directory along with the Python scripts. Compile the helper once. On each node substitute the wrapper for the direct benchmark command.

```bash
gcc -O2 -Wall -o port-priority port-priority.c
BENCH_COUNTER_HCA=mlx5_0 python3 counters.py "$NODE" 26
```

The helper uses read-only ethtool requests. The wrapper measures the entire local benchmark process including warmup and all arms. These interface counts may include other traffic. They can confirm a class carried bytes but cannot separate individual communicators or measure switch scheduling. The summarizer records available byte deltas by priority and node, without interface names. An empty mapping means no nonzero priority byte deltas were available.

### Dedicated Mooncake adapter with seven training adapters

The split applies to host network ports. Both trainer hosts keep eight GPUs active. To use it in the trainer's role-local `PRL_R3_CONFIG`, merge the following keys into `qos` and set the same `trace_devices` value on the publisher. Match the exact HCA names and ports to the nodes in your allocation.

```json
{
  "qos": {
    "training_hca": "=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1,mlx5_4:1,mlx5_5:1,mlx5_6:1",
    "trace_devices": "mlx5_7"
  }
}
```

For the three-host harness, start with the [reproduction recipe](#reproduce), use a separate run number per layout and include `rails.py` in the copied modules. The harness converts the list of names below to the role-local selector using port 1 and passes it through the same QoS setup as the trainer. `devices` is ordered by node index. Keep all three entries fixed across layouts.

```json
{
  "ng": 8, "rail_test": true,
  "training_hcas": ["mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3", "mlx5_4", "mlx5_5", "mlx5_6"],
  "devices": ["mlx5_7", "mlx5_7", "mlx5_7"],
  "tc": 186, "training_fifo_tc": 186, "trace_tc": 0,
  "steps": 26, "repeats": 8, "quota": 286
}
```

Add mlx5_7 to the training list for the eight-port shared baseline. Replace mlx5_6 with mlx5_7 for a seven-port control that still shares a port. Use the same port selection with replay enabled and the same documents and model seed. A new process group is created for each launch. The stress test uses one normal-stream group for solo, continuous and fixed reads. It reverses the trial order on alternating repetitions.

To check isolation, inspect both trainers' `solo_probe` TX and `rdma_probe` RX byte counts in the summary. These warmup intervals measure training alone and reads alone respectively. Probe synchronization generates a small amount of additional traffic. `traffic_by_node` covers the whole case including warmup. Counters include unrelated traffic on the host and can differ from application payload sizes. Missing ports do not establish isolation.

### Cross adapter layout with NCCL stream priority

Keep the same three hosts for all eight launches. Set both `rail_test` and `compare_streams` to true with the adapter settings above. Each trainer keeps all eight GPUs. The shared layout adds `mlx5_7` to the training list while Mooncake stays on that port. Keep bulk, FIFO and trace traffic classes fixed across the four cells. Each launch creates a normal and a high-priority NCCL process group. Each group gets the same model seed, warmup length and number of optimizer steps.

| Runs in order | Training port counts | Workload per repetition | Repetitions per launch |
|---|---|---|---:|
| 41–44 | 8, 7, 7, 8 | Replay, eight 524288-token documents, raw 2N, both streams | 6 |
| 45–48 | 7, 8, 8, 7 | Solo, continuous reads and fixed 286 reads per rank, 26 steps each, both streams | 4 |

For replay use `replay=true`, `master=true`, `slab=true`, `capacity_mib=6144`, `encoder_width=256`, `window=2`, `steps=8`, `tokens=524288` and `modes=["raw2N"]`. For stress use the example above with `repeats=4`. Each stress repetition pairs normal and high for each load, reversing the full sequence every other repetition. The two solo probes check training port use for both communicators. The RDMA probe checks the read path.

When following the [launcher recipe](#reproduce), generate a random `worker_id` once per persistent node launcher and include it alongside `code` in every `exit-<run>.<node>.json`. Keep the same launcher alive between runs. Wait for all three successful exits before advancing. Run the following in the shared work directory.

```bash
python3 summarize.py . 41 42 43 44 45 46 47 48 > factorial-results.json
python3 factorial.py factorial-results.json
```

The comparison checks launcher identities, per-workload settings, replay digests and read counts. It pools timed trials for each cell, reports the two launch medians separately and pairs stream priorities by repetition within a launch. A positive paired reduction means a faster high-priority run. The two port layouts use separate communicators in separate launches, so compare their distributions and check both launch orders.

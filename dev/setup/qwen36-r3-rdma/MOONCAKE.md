# Mooncake R3 over P2P

See [durable replay](RECOVERY.md) for GPFS-backed frames, checkpoint recovery and the four-host CPU test.

See [three-host H200 measurements and reproduction](training/README.md) for the FSDP replay and weight broadcast tests.

[CPU measurement receipts](cpu-results.json) include per-mode timings, R3 byte counts, receive-interface counters and write latencies. The `processes` and `cp32` sections use independent rank processes. The `threaded` section shares one interpreter. The `overlap` section measures concurrent publication and consumption.

## Where placement happens

For job-wide R3 and weight placement, see the [optional Mooncake Master extension](master/README.md). The following describes the default local-router mode.

The experiment uses the Mooncake Transfer Engine directly. In the [Python binding](https://github.com/kvcache-ai/Mooncake/blob/v0.3.7.post2/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L699) a batch READ takes a peer session and address ranges. [P2PHANDSHAKE](https://github.com/kvcache-ai/Mooncake/blob/v0.3.7.post2/mooncake-transfer-engine/src/transfer_metadata.cpp#L100-L104) exchanges metadata between peers. [Store master replica allocation](https://github.com/kvcache-ai/Mooncake/blob/v0.3.7.post2/mooncake-store/src/master_service.cpp#L383-L393) applies to Store puts. It is outside the call path of these registered-memory transfers. The same separation holds in [0.3.10.post2](https://github.com/kvcache-ai/Mooncake/blob/v0.3.10.post2/mooncake-transfer-engine/src/transfer_metadata.cpp#L143-L148). Use the stock wheel.

* The rollout worker's `PayloadServer.put` registers an immutable sample and publishes its descriptor only after all staging reads have completed. Each writer, relay and trainer process has a bounded pool of registered memory. The writer keeps the original for checkpointing and ordinary HTTP reads. The trainer fetches the descriptor over HTTP. The bulk fields use Mooncake.
* A directed edge has serialization time in seconds equal to bytes divided by `mib_s * 2**20`. Departure is the later of arrival and the link's next available time, plus `queue_ms`. Propagation follows serialization. FIFO Dijkstra minimizes predicted arrival for each chunk. Virtual reservations are shared among concurrent calls on a writer. They describe predicted contention, with no cluster-wide telemetry. Equal paths are grouped into one batch per hop. A direct route leaves data at source. On a longer route, each intermediate pool pulls its parts and the trainer pulls from the last intermediate. Capacity exhaustion fails the put.
* Stage-major R3 storage supports arbitrary ordered lists of layer IDs. For a writer configured with `cp=N` and `chunks_per_cp=K` (default 2), each stage has up to K × N logical ranges per document. Cut i is at `floor(i * tokens / (K * N))`. This stores no rank assignment. A consumer can use a different CP degree. The rank reads byte intersections in consumer order, including truncation and repeated padding. The recipe uses Prime's contiguous `setup_cp_params` layout. The separate `Reader(order="zigzag")` option maps aligned documents to chunks `r` and `2*cp-1-r`. Only use that option with matching token order. The transport does not change attention or implement a PP model scheduler.
* R3 has no rank-zero relay. The existing world collective waits for all consumers before one rank per data group issues deletes. On read error, the step fails collectively before releases. A failed transfer or a lost delivery acknowledgement can leave registrations pinned. Restart the affected job processes after ambiguous transport failures. Idle scratch buffers are evictable. Checkpoints contain self-contained sample bytes. Retained stores keep a durable copy and republish it on demand after releasing the live registration. A checkpoint file can share a batch with live samples. Vision models still need the full routing sequence before their internal CP split.

## Run in training

Follow the [setup](README.md). The recipe prepares the Mooncake runtime by default after checking both upstream trees. Install the inference extras on every participating host. General Prime-RL runs outside this recipe still opt in to rank-local R3 via `PRL_R3_CONFIG`.

```bash
bash "$experiment/prepare.sh" "$runtime"
```

Set `PRL_R3_CONFIG` to a role-local JSON file and `PRL_NODE_IP` to an address reachable by all peers. Use a trusted, isolated job network and private metadata directory. Session addresses grant access to memory. HMAC authenticates relay control messages only. The HTTP and Transfer Engine data paths require network isolation. Use a new secret for every run, shared through a protected file.

```bash
(umask 077 && head -c 32 /dev/urandom > "$private_dir/relay.key")
```

Example configuration for a slow rollout worker with two reachable staging pools follows. Assign each other producer its own site name and its outgoing edges. Addresses below are placeholders.

```json
{
  "site": "slow", "target": "train", "cp": 4, "protocol": "tcp",
  "capacity_mib": 32768, "engines": 8,
  "field_targets": {"sampler_support": "train", "logprobs": "train"},
  "secret_file": "/private/job/relay.key",
  "peers": {"local": ["192.0.2.1", 24001], "fast": ["192.0.2.2", 24001]},
  "links": [
    {"src":"slow","dst":"train","latency_ms":12,"mib_s":128},
    {"src":"slow","dst":"local","latency_ms":4,"mib_s":1100},
    {"src":"slow","dst":"fast","latency_ms":2,"mib_s":1550},
    {"src":"local","dst":"train","latency_ms":0.15,"mib_s":3900},
    {"src":"fast","dst":"train","latency_ms":2,"mib_s":1024}
  ]
}
```

For each relay use its own `site`, `capacity_mib`, `protocol`, `engines`, `peers` and `secret_file`. Start one relay per intermediate pool with `uv run --no-sync python -m prime_rl.transports.r3p2p.runtime` before publishing. For direct-only jobs, omit peers and the secret and provide the producer-to-trainer edges. A trainer rank can use the following file.

```json
{"site":"train","protocol":"tcp","capacity_mib":4096,"cache_mib":768,"engines":1,"inflight":2}
```

`capacity_mib` is per process and limits registered bytes. Leave headroom for other columns, transient copies and trainer tensors. For PP, configure `stages` on writers as lists of routing-layer IDs in each consumer's order and optionally set `target` to a list of trainer sites in stage order. The default is one stage. Use `field_targets` to override individual field destinations. All other fields default to the final trainer site. The recipe does not produce dense vocabulary logits.

The [two-host launcher](README.md) checks an actual engine probe, eight rank receipts per training step, policy versions and expert checksums. It uses a dedicated sync process on each host. Additional env worker pools require separate deployment.

## Training trace tensors

Set `PRL_R3_CONFIG` on the rollout store, env workers and trainer processes.
Enable the [patched Master](master/README.md) on every participant for global
capacity and path planning. Without a Master, each writer plans locally.
This also applies to samples without routing or sampler support. For example,
the writer can add these settings to the configuration above.

```json
{
  "cp": 32, "chunks_per_cp": 4, "compression": "zstd", "zstd_workers": 4,
  "field_targets": {"encoder_states": "train", "candidate_logits": "train", "sampler_support": "train"}
}
```

Publish extra fields on the completed rollout branch before `PayloadHook.keep`.
The producer must supply one row per original token, including context. For a
ragged tensor, supply one count per token and flatten the entries in row order.

```python
from prime_rl.transports.r3p2p.tensors import attach_trace_tensor

attach_trace_tensor(trace, branch.index, "encoder_states", states)  # [tokens, hidden]
attach_trace_tensor(
    trace, branch.index, "candidate_logits", logits, counts=counts, alignment="label"
)
```

NumPy and PyTorch inputs are supported, including torch BF16. An integration
can also supply `branch.encoder_states` or `branch.trace_tensors` directly.
The hook consumes attached tensors and keeps only references in trace metadata.
Do not put large tensors in arbitrary trace metadata. The stock Qwen recipe
does not export encoder states or replace its trainable vision encoder.

Each sequence uses up to `cp * chunks_per_cp` independent token ranges.
Chunks have no rank assignment. The reader maps the actual CP slice to each
document, fetches intersecting frames once per field and document, and clips
after decompression. A label-aligned field starts one row ahead, matching
the trainer's next-token shift. Missing fields and padding produce zero rows
or zero counts. Repeated fields must agree on dtype, trailing shape and alignment.

The trainer delivers rank-local CPU tensors in `trace_tensors` with shape
`[1, rows, ...]` and ragged counts in `trace_tensor_counts` with shape
`[1, local_tokens]`. Dense fields matching explicit model forward parameters
are copied to the model device. To consume ragged fields or rename arguments,
define a model adapter. For example, a decoder accepting these three arguments
can implement the following method.

```python
def prepare_trace_inputs(self, values, counts, *, device):
    return {
        "encoder_states": values["encoder_states"].to(device),
        "candidate_logits": values["candidate_logits"].to(device),
        "candidate_counts": counts["candidate_logits"].to(device),
    }
```

Unsupported arguments fail before forward. An adapter cannot overwrite existing
model arguments. A model which shards vision inputs internally must handle the
rank-local fields at its own shard boundary.

Standard token columns with a common destination share frames. The trainer
reads the requested prefix on each rank for global packing and loss masks.
Credit and reference scores can be updated independently. Multimodal references
are stored as chunked metadata and reconstructed in full. External image files
remain in their original locations. Keep enough source capacity for live samples
and enough CPU memory for decoded tensors. A large field can span multiple
bounded Mooncake reads. Independent frames do not reduce decoded tensor size.
For checkpointing and local HTTP publication, a generic tensor larger than
1 GiB uses a list of binary parts, avoiding MessagePack's single-field size
limit. These parts are independent of the token cuts used by Mooncake. The
producer still materializes a complete sample in host memory.

## End-to-end timing

The timings below predate general trace tensor support. They cover the stated
R3 and sampler payloads only. New `bench_r3.py` runs include ordinary token
traffic in measured reads and break it out in `requests.field_bytes`.


Use `e2e_s` as the primary comparison within the same arrival window, host
allocation and workload. [Historical CP timings](e2e-results.json) include
the scheduled arrival window and setup before the first trainer read.
[Top-p and joint timings](topp-results.json) also report E2E in seconds.

* `wall` measures from scheduled publication start until all trainers finish
  reading and verifying. Concurrent reads overlap publication. The multi-host
  harness excludes the common cleanup after all modes run.
* `shared_setup` estimates a separately replayed mode by adding its measured
  read time to the first mode's start offset. This includes waiting for the
  writers, fixture preparation and process warmup once. Even direct reads
  share the staged publication. The diagnostic `write_plus_read_s` omits the
  gap between the last write and the first read.
* `phase_sum` adds the Master benchmark's historical `publish_s` and
  `consume_s`. It includes per-batch release and excludes accounting in
  between. New runs measure wall time through the last batch release.

The timing files identify the replay mode and the source result file.
The original three producer, single trainer runs use CP4. Four trainer hosts
use CP32. Weight transfer uses sender-to-final-acknowledgement elapsed time.
Solver and compression-only timings describe individual components.

## Top-p replay

Set `top_p = 0.95` in the existing `[orchestrator.train.sampling]` table and use a
positive temperature. The RL entrypoint enables sampling mask capture for managed
inference. For standalone inference set `enable_return_sampling_mask = true`.
Keep `PRL_R3_CONFIG` on both sides. The transport works with or without router replay.
A writer can use these options alongside its existing site and master settings.

```json
{"cp":32, "chunks_per_cp":4, "compression":"zstd", "zstd_workers":4,
 "support_compression":"zstd", "field_targets":{"sampler_support":"train"}}
```

Each sample stores its counts, replay flags, candidate IDs and optional per-ID
logprobs in token-aligned CSR frames. The writer shifts interior cuts by one row
for next-token prediction. The first row remains available for checkpoint and
full reads. The last PP target is the default support destination. Set
`field_targets.sampler_support` to override it. The optional `support_compression`
inherits `compression`. Use `"none"` to keep support raw when R3 uses Zstd. Both
fields share a writer's compressor and use the same placement and capacity
accounting. Update writers and trainers together before starting a job.

The trainer requests whole intersecting frames once per rank, even if both
zigzag slices are in the same frame. Adjacent ranks can still share a boundary
frame. Candidates outside the local label interval stay out of the transfer
unless they share a requested frame. Counts and flags are zero-filled outside
that interval in the trainer's packed view. The existing loss shifts the view
once and selects its CP rows. Score centering needs the full sampler distribution
for validation and the ragged gather. It opts into full reads on each rank.
Dummy batches skip support reads. Each participating PP reader still receives
its CP slice of support. The trainer still packs the global token logprobs before the CP split.

### Reproduce the CPU comparison

Follow the [master build instructions](master/README.md) and set `R3_MASTER_BIN`.
The benchmark launches a private patched master. Run each command separately.

```bash
bench=(uv run --no-sync python dev/setup/qwen36-r3-rdma/bench_master.py
       --binary "$R3_MASTER_BIN" --samples 512 --window 30 --multiplier 4 --zstd-workers 4)
"${bench[@]}" --payload topp --compression zstd --uncut
"${bench[@]}" --payload topp --compression none
"${bench[@]}" --payload topp --compression zstd
"${bench[@]}" --payload both --compression zstd
"${bench[@]}" --payload topp --order packed --compression zstd --uncut
"${bench[@]}" --payload topp --order packed --compression none
"${bench[@]}" --payload topp --order packed --compression zstd
```

[Run counters](topp-results.json) cover one CPU host running Mooncake TCP over
loopback, three producer sites, one 1 GiB relay, four trainer pools and 32
logical CP ranks. Configured directed link costs drive the master's choices.
The host does not impose those delays on TCP. Each run publishes the same
512 shuffled 256–512 Ki-token documents with four producer threads and a
30-second uniform arrival schedule. The read phase starts after all writes
finish and uses 128 four-document batches. Per-document zigzag is the benchmark
default. Training uses contiguous packed CP. The single-frame control sets the
writer's CP hint and multiplier to one while retaining 32 consumers.

`publish_s` includes waiting for arrivals, queueing, fixture generation, reference
hashing, encoding, placement and staging. `put_worker_s` sums only concurrent
writer calls and can exceed elapsed time. `read_verify_s` includes trainer reads,
decompression, assembly and SHA-256 checks. `consume_s` also includes release.
`read_bytes` counts trainer data transfers only. The timed paths use
`Writer.put`, `Reader.packed_support` and, for joint replay, `Reader.packed`.
HTTP descriptors, the model and accelerator kernels are outside this timing.

The synthetic fixture leaves the first quarter of each document empty. Other
rows use the smallest K covering 0.95 of a geometric distribution with a
per-token decay sampled uniformly from 0.1 to 0.9. IDs are synthetic and
distinct within each row. Per-candidate logprobs are omitted in timing and
covered by the live integration tests. Candidate entropy and width affect both
compression and runtime. Measure on representative traces before choosing a codec.

## Weight synchronization in training

The recipe's `mooncake_sync.py` bootstraps the model and transfers each completed version directory from the filesystem weight sender. The local filesystem interface for the engines stays intact. A single registered chunk can span several files. Each target receives into an unpublished directory, verifies file lengths and SHA-256 digests, and acknowledges staging. The trainer authorizes publication only after every target has verified. The target atomically renames the directory. The trainer waits for all engine versions and matching expert checksums before writing the existing applied marker. Step zero also checks decoder output and returns the initial engine layout. A failed update does not release the trainer. A failure during application can leave engines on different versions and requires job recovery.

Use a private, fresh shared state directory for rendezvous, manifests and receipts. Chunk descriptors and acknowledgements use persistent HMAC-authenticated TCP control connections. File payloads use Mooncake. Restrict the network to trusted participants. The staging limit excludes local checkpoint files, model/application memory and engine overhead. Ensure the local filesystem has space for retained versions. Each transfer rank is one sync process per replica host, independent of vLLM's tensor and expert ranks.

* Two hosts default to TCP with a 256 MiB staging budget per sync process. Set `PRL_MOONCAKE_PROTOCOL=rdma` on both hosts for a shared verbs fabric. This selects Mooncake's own RDMA transport for bootstrap, updates, the native probe and the generated R3 configs. Model training collectives are separate.
* Set `PRL_WEIGHT_CONFIG` to the same JSON file on all peers for a custom topology. For each rank specify `capacity`, optional `occupied` (bytes), `protocol` and `peer_protocols`. For example, set `"protocol":"tcp","peer_protocols":{"local":"rdma"}` on trainer and `"protocol":"tcp","peer_protocols":{"trainer":"rdma"}` on local. Both endpoints must agree. Explicit R3 configs use the same keys for protocol selection and their own site IDs. A relay may receive over TCP and serve over RDMA. It registers the same buffer on both engines. Pool capacity counts the buffer once. `registration_bytes` accounts for each registration and `protocol_bytes` counts completed READs separately.
* Standard Linux Mooncake builds auto-discover HCAs. The adapter scopes `MC_FORCE_TCP` and `MC_FORCE_HCA` to engine initialization, checks for a verbs device and Mooncake topology when requesting RDMA and rejects missing protocol endpoints. Use an RDMA-capable wheel, accessible HCAs and appropriate memlock limits. CPU validation covered real TCP and simulated verbs selection. Hardware RDMA remains unmeasured.
* The first target is the inference host managed by `run.sh`. It needs a direct probe connection to the trainer. For each other replica, run `uv run --no-sync python "$experiment/mooncake_sync.py" rollout --site fast` (substitute its configured name) with `PRL_TRANSFER_STATE=${run_dir}.mooncake`, `PRL_NODE_IP`, `PRL_LOCAL_DIR`, `PRL_TARGET_STEPS` and the shared weight configuration. Launch its matching eight-engine EP8 pool separately after `model-ready`, using the local model and broadcast directories, the same boot map workflow, expert checks and ports 8100–8107. The recipe only provisions the primary inference service. Broadcast peers must consume identical updates and produce matching layouts.

To compile an offline pipeline plan, edit the [sample topology](weight-topology.json) with the measured links and free staging budgets. Run the following command and set `PRL_WEIGHT_CONFIG` to its output. The resulting file contains both the topology and the winning schedule. OR-Tools is only needed offline.

```bash
PYTHONPATH="$runtime/src" uv run --no-project --script "$experiment/weight_broadcast.py" \
  "$experiment/weight-topology.json" --export-case limited --timeout 1200 > "$private_dir/weights.json"
```

With a plan the sync process repeats the solved window, shortening or skipping chunks in the last window. It preserves the local event order and advances on actual READ completions. A rank holds a chunk until its final child acknowledges. Different update sizes or actual transfer costs can change optimality. Without a plan supply the selected topology object directly, with an optional `block_bytes` capped by the smallest free budget. The runtime then builds a shortest-path tree per block. Only rollout targets serve as forwarders in this runtime.


## Reproduce on four CPU hosts

Use Python 3.12, the prepared Prime runtime and its environment dependencies on four Linux hosts. The measurements use CPU PyTorch 2.7.1, NumPy 2.5.5 and Mooncake Transfer Engine 0.3.7.post2. The inference extra in this branch requests a newer engine. Run `test_r3p2p_live.py` to check the installed wheel. Allocate 80 GiB and 20 CPU cores per host for the large run. The two forwarding hosts hold their originals and additional staged copies. Use a fresh shared directory for each case, with a new 32-byte file named `secret` for the benchmark. Set `site` to one of `local`, `fast`, `slow` and `train`, one per host. Use a routable hostname and set `R3_INTERFACE` if the receive interface differs from `eth0`.

```bash
cd "$runtime"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
gcc -O2 -shared -fPIC "$experiment/bench_tcp.c" -ldl -o /tmp/r3-tcp.so
run_r3_cpu() {
    uv run --no-sync env LD_PRELOAD=/tmp/r3-tcp.so R3_SOCKET_BUFFER=0 \
        "$runtime/.venv/bin/python" "$experiment/$1" "$2" "$site" "${@:3}"
}

# Run each command on all four hosts and wait for all roles before the next case.
run_r3_cpu calibrate_r3.py "$calibration"
run_r3_cpu calibrate_r3.py "$shaped" --shaped
run_r3_cpu bench_r3.py "$threaded" --samples 512 --tokens 524288 --window 150
run_r3_cpu bench_r3.py "$processes" --samples 512 --tokens 524288 --window 150 \
    --rank-processes --modes direct routed placed-full zigzag root
run_r3_cpu bench_r3.py "$pipeline" --samples 24 --window 10 --overlap
```

The optional preload sets TCP_NODELAY on new TCP sockets in that process. Zero keeps kernel buffer autotuning. A positive value requests fixed receive/send buffers. The emulator adds a serialization queue per directed R3 link and propagation delay before actual TCP reads. The process test shares the queues between ranks. HTTP columns and control traffic run over the real unshaped network. These are simulated sites, with no host-wide NIC or driver changes.

The benchmark generates deterministic synthetic expert IDs, encodes a `BranchSample`, calls the payload server, shuffles references after the write barrier, uses `StepBatch`, `prepare_batch`, `materialize_micro_batches` and `DataLoader._micro_batch_to_tensor`, and verifies SHA-256 on the resulting CPU tensors. All modes reuse the same published data. `direct` reads original chunks, `routed` reads placed chunks, `placed-full` reads every byte on every CP rank and then calls `shard_for_cp`. `root` uses one full reader per data group with local CPU clones of the four slices. It omits GPU scatter. `zigzag` checks aligned per-document order. EP8 describes the 2 × CP4 rank layout. The benchmark runs no expert kernels. Read timers include HTTP, materialization and hashing. They exclude staging, process initialization and the write window. Check the per-mode JSON, `summary.json` and all four `.exit` receipts. Only release results with all expected hashes, byte counts and zero live registrations.

## CP32 across four trainer hosts

Use seven distinct hosts. Assign the three producers as above and set the trainer roles to `train`, `train1`, `train2` and `train3`. Run the following command once per host, using a fresh shared directory. Each trainer hosts eight processes in one CP32 group. PP and DP are both one. This tests the trainer data path without instantiating the model. The model's EP8 mesh cannot span CP32.

```bash
run_r3_cpu bench_r3.py "$cp32" --trainers 4 --rank-processes \
    --samples 512 --tokens 524288 --window 150 --modes direct routed zigzag placed-full
```

Each trainer gets a fixed quarter of each trainer-site link's bandwidth and the same propagation delay. Each host shares its allowance across all eight ranks and their concurrent reads. The first host uses a shared start barrier per mode and measures from the earliest start to the last completion across hosts. Use synchronized clocks and check `start_skew_ms`. The four trainer pools hold distinct rank ranges 0–7, 8–15, 16–23 and 24–31. For a 512K-token sample, each rank consumes two 2.5 MiB ranges. All 32 ranks together check 32,768 chunk hashes per mode. The full control pulls 2,560 GiB, with 640 GiB per trainer. Each chunked mode pulls 80 GiB, with 20 GiB per trainer. These are R3 bytes only. The other HTTP columns are still duplicated across CP ranks.

## Variable-length packing and storage granularity

The rollout worker publishes each sample independently, before the trainer shuffles references. The writer only needs the desired number of logical pieces. The trainer determines the mapping to CP ranks **after packing**. There is one registration for the original R3 tensor per sample, plus staging buffers grouped by route. A chunk is an address range. No R3 files or Store objects are created per chunk. Smaller chunks can still cost descriptor bytes, routing decisions and Transfer Engine operations. The two halves read per document by zigzag are defined by the consumer CP degree regardless of storage granularity.

Use seven hosts for CP32 or four for CP4. Supply a new shared run directory and secret for each case. The same private reference cache may be reused across cases. It holds expected digests keyed by ordered IDs, lengths and the producer checksums, independent of the storage multiplier.

```bash
# Set trainers=1 for CP4 or trainers=4 for CP32. Run on every role.
for k in 2 3 4 8 16; do
    modes=(routed whole zigzag)
    if (( k == 2 )); then modes=(direct routed whole zigzag placed-full); fi
    if (( k == 3 )); then modes+=(whole-zigzag); fi
    run_r3_cpu bench_r3.py "$sweep/cp-$trainers-k-$k" --trainers "$trainers" \
        --rank-processes --four-docs --samples 512 --tokens 524288 --window 150 \
        --chunks-per-cp "$k" --reference-cache "$sweep/checks" --modes "${modes[@]}"
done
```

Each run includes the two endpoints of the 256–512 Ki token range and 510 uniform draws on a 64-token grid (seed 2026). This keeps each document compatible with the CP32 zigzag token order. Independent tests exercise ragged truncation and padding. To enforce exactly 128 four-sample rows, call the real `prepare_batch` on each group of four shuffled references with room for four maximum-length documents, then use the trainer's `balanced_partition` to distribute the rows. A single unconstrained first-fit packing call could produce other row sizes. The original 80K training recipe is unchanged.

* `routed` uses the production reader for exact subranges in contiguous packed order. Two ranks may touch the same storage chunk without transferring the same bytes. `whole` rounds each interval outward to storage boundaries and discards excess bytes on the trainer. This benchmark-only control quantifies overfetch.
* `zigzag` reads two token ranges per document, eight per rank per row. When K is even, all those boundaries coincide with storage cuts. At K=3, `whole-zigzag` measures the extra traffic of rounding outward.
* The packed reference regenerates each original document and checks its producer hashes before hashing consecutive rank slices independently of the production gather. Each rank result must match its full expected digest. The zigzag check compares each of its eight ranges with the corresponding producer hash. Timers exclude reference generation. A per-host assertion checks transferred bytes against a separate overlap calculation.
* `manifest_bytes` is the sum of serialized placement descriptors, excluding tensors and other columns. The original and placed addresses are both included. HTTP serves this metadata again to each CP reader. `regions` counts ranges passed to Mooncake, and `batches` counts calls to its batch READ API. Read CPU seconds sum process time across ranks. Writer CPU includes synthetic data generation, hashing, encoding and staging. These measurements do not isolate allocator overhead.

### Variable-length CPU results

[Aggregate measurements](variable-results.json) cover 202,971,648 tokens and 60.49 GiB of 35B-A3B R3. Each run uses 128 four-document rows. All 128 rows cross storage boundaries under packed CP. All exact reads transfer 60.49 GiB. The whole columns round outward in packed order. Region and batch counts refer to exact packed reads. Times are single trials, with different process histories and fixed mode order.

| CP | Cuts | Metadata MiB | Regions | READ batches | Whole GiB | Whole s | Packed s | Zigzag s | Put p95 ms | Writer CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2N | 0.59 | 4,480 | 1,135 | 66.57 | 38.48 | 33.09 | 34.94 | 850 | 464 |
| 4 | 3N | 0.85 | 6,528 | 1,152 | 64.54 | 38.97 | 33.79 | 36.16 | 666 | 433 |
| 4 | 4N | 1.11 | 8,576 | 1,142 | 63.53 | 39.61 | 33.37 | 34.75 | 714 | 433 |
| 4 | 8N | 2.15 | 16,768 | 1,328 | 62.01 | 39.41 | 34.30 | 36.34 | 726 | 431 |
| 4 | 16N | 4.23 | 33,152 | 1,439 | 61.25 | 38.75 | 34.51 | 37.06 | 747 | 428 |
| 32 | 2N | 4.23 | 36,736 | 6,452 | 68.04 | 35.64 | 47.24 | 33.13 | 659 | 431 |
| 32 | 3N | 6.31 | 53,120 | 6,635 | 65.52 | 33.95 | 32.08 | 31.99 | 653 | 435 |
| 32 | 4N | 8.39 | 69,504 | 6,939 | 64.26 | 34.23 | 32.40 | 32.66 | 670 | 435 |
| 32 | 8N | 16.72 | 135,038 | 7,133 | 62.38 | 32.89 | 33.09 | 33.98 | 668 | 438 |
| 32 | 16N | 33.37 | 266,109 | 7,172 | 61.43 | 33.59 | 33.53 | 34.33 | 753 | 448 |

* At 2N, direct packed reads took 163.70 s for CP4 and 170.71 s for CP32. Placement reduced this to 33.09 and 47.24 s (4.95× and 3.61×). With identical placement, each rank pulling the full batch cost 122.58 s and 938.77 s (241.96 and 1,935.69 GiB). Rank-local reads gave 3.70× and 19.87× speedups. Neither comparison includes write time. These are separate controls with a shared optimized measurement.
* An exact read can take longer despite saving bytes. The CP32 2N packed read took 47.24 s, versus 35.65 s reading whole chunks. Its rank CPU time was also higher. These trials do not establish a stable timing advantage of 3N over 2N. At 3N, whole-chunk zigzag reads took 47.79 s on CP4 and 42.07 s on CP32, transferring 80.65 GiB in each case. Odd multiples can straddle the two per-document ranges even on aligned inputs.
* All ten runs required 512 original and 340 staging registrations and released all of them. Registered bytes include staged copies and vary slightly with placement. At CP32, moving from 2N to 16N multiplies descriptor size by 7.9 and increases packed regions from 36,736 to 266,109. Grouping regions by session limits the increase in batch calls. Finer cuts reduce overfetch for the whole-chunk control only. Use one raw range if the entire sample goes to one pool. Start with 2N when chunk-level placement is useful.

### One range per sample

[No-split receipts](uncut-results.json) use the same 512 documents, seed, CP/PP consumers and 128 packed rows per CP run as the multiplier sweep. The full packing SHA-256 for each CP degree matches across all runs. Three additional trainer instances resumed on different physical hosts before this control. Treat small timing differences as inconclusive. Each measurement is one trial.

In the writer config, set `cp=1` and `chunks_per_cp=1` to publish a single range per stage, leaving trainer CP unchanged. Here PP=1. In the benchmark, `--unchunked` records a multiplier of zero to denote one range per document. The last two values in each data cell below give R3 GiB and read seconds. A Zstd 1 reader fetches and decodes a document at most once for the two zigzag intervals of a rank. Raw 1 reads exact byte offsets. The whole-document control rounds raw packed reads to the full document, transferring 109.11 GiB in 55.23 s at CP4 and 543.41 GiB in 201.53 s at CP32.

| CP | Format and ranges | Stored GiB | Packed GiB / s | Zigzag GiB / s | Metadata MiB | Put p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | Raw 1 | 60.49 | 60.49 / 30.51 | 60.49 / 31.70 | 0.13 | 806 |
| 4 | Raw 2N | 60.49 | 60.49 / 33.09 | 60.49 / 34.94 | 0.59 | 850 |
| 4 | Zstd 1 | 16.70 | 30.12 / 62.21 | 66.79 / 96.93 | 0.14 | 1444 |
| 4 | Zstd 2N | 16.70 | 18.38 / 38.92 | 16.70 / 41.24 | 0.60 | 1733 |
| 4 | Zstd 4N | 16.70 | 17.54 / 40.35 | 16.70 / 40.67 | 1.12 | 1725 |
| 32 | Raw 1 | 60.49 | 60.49 / 26.33 | 60.49 / 27.13 | 0.13 | 751 |
| 32 | Raw 2N | 60.49 | 60.49 / 47.24 | 60.49 / 33.13 | 4.23 | 659 |
| 32 | Zstd 1 | 16.70 | 150.00 / 77.44 | 534.31 / 214.63 | 0.14 | 1316 |
| 32 | Zstd 2N | 16.71 | 18.80 / 25.18 | 16.71 / 27.14 | 4.24 | 1977 |
| 32 | Zstd 4N | 16.73 | 17.77 / 24.68 | 16.73 / 25.62 | 8.40 | 2163 |

* At CP32, splitting a whole zstd frame into 4N independent frames reduced packed read time by a factor of 3.14 and zigzag time by 8.38. The 32 ranks read 16,384 frames for Zstd 1 zigzag. Each rank needed a slice of every document and therefore decoded the whole corpus.
* Raw 1 already reached the minimum byte count in both orders. Its CP32 commit plus packed time was 177.58 s versus 177.63 s with Zstd 4N. The latter transfers 70.6% fewer packed R3 bytes but takes more CPU and increases put p95. At CP4 the raw single range was fastest for both orders.
* Use one raw range when a sample has a single destination and bandwidth is sufficient. Use independent frames when compressing long documents for CP. Re-evaluate the codec on actual rollout traces and account for the CPU budget before enabling it.

```bash
# Fresh shared directories, with one secret per run. Use the same settings on every role.
run_r3_cpu bench_r3.py "$raw_one" --trainers "$trainers" --rank-processes --four-docs \
    --unchunked --samples 512 --tokens 524288 --window 150 --modes routed whole zigzag
run_r3_cpu bench_r3.py "$zstd_one" --trainers "$trainers" --rank-processes --four-docs \
    --unchunked --samples 512 --tokens 524288 --window 150 --zstd --modes routed zigzag
```

## Optional per-chunk zstd

Set `"compression":"zstd"` in a producer's `PRL_R3_CONFIG`. Default `"none"` enables exact byte subranges for routed experts. Ragged support always uses complete frames. Readers recognize the codec in each manifest, so both representations may coexist within a batch. Both routed experts and sampler support use the sparse delta codec settings in the parent experiment (pyzstd level 1 with frame checksums). The parent R3 path sent uncompressed routes.

Each stage is cut in token space first. The producer concatenates independent frames into one registration, using compressed sizes for routing and registration. The trainer fetches each intersecting frame, checks its length and checksum, decompresses and selects the requested bytes. Packed boundaries can cause duplicate frame transfers. Retained checkpoint bytes are restored in original token and layer order.

### Parallel compression

Set the following fields in the writer's `PRL_R3_CONFIG` to use four compression workers.

```json
{"compression":"zstd","zstd_workers":4}
```

The default is one, which runs inline on each calling thread. Larger values create
one shared thread pool per Writer. Each sample submits at most that many contiguous
groups of frames. A single frame always runs inline. Each thread reuses a native
Zstd context and ends each chunk with `FLUSH_FRAME`. Results are concatenated in
input order before placement. Readers, checksums, per-frame size validation and
the manifest format stay unchanged. The `compression_cpu` counter sums caller
and worker CPU seconds. It can exceed elapsed time.

Budget workers across all writers on a host. With three writers, four workers
each can use up to twelve compression threads for split samples. Start with one
if many producers already compress different samples concurrently. Larger thread
counts also require space for independent compression contexts. The outer pool
handles parallelism, with no nested Zstd worker pool.

Both `bench_r3.py --zstd` and `bench_master.py --compression zstd` accept
`--zstd-workers`. Run `bench_zstd_workers.py` on a CPU worker to isolate encoding.
It times the same 384 Ki-token sample at CP32, verifies each output against
one-shot compression, and reports medians after one warmup at each setting.
With the optional `zstandard` C extension installed, pass `--native` to also
time its `multi_compress_to_buffer` API. The benchmark validates that output
by decoding each frame with pyzstd. The two bindings can bundle different
versions of libzstd.

[CPU worker timings](zstd-worker-results.json) for a single 120 MiB synthetic
sample on a 20-CPU machine. Values are median milliseconds across five measured
encodes including concatenation, excluding sample generation and digest checks.
The worker columns use pyzstd 0.19.1 with libzstd 1.6.0. The native batch
control uses zstandard 0.25.0 with libzstd 1.5.7.

| Frames | Original serial | 1 worker | 2 workers | 4 workers | 8 workers | 16 workers | Native batch, 4 threads |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 565.27 | 573.54 | 392.25 | 260.64 | 200.37 | 146.07 | 259.52 |
| 128 | 565.39 | 563.68 | 389.40 | 261.24 | 185.68 | 144.59 | 255.62 |
| 512 | 633.94 | 633.39 | 431.57 | 286.38 | 202.97 | 142.90 | 278.80 |

At 128 frames, four workers reduced elapsed time by 54% and increased aggregate
CPU time from 565 to 902 ms. Sixteen workers consumed 1,417 ms of CPU. The
[512-sample replay](master/README.md#parallel-zstd-in-the-writer) used four
workers per writer and reduced publication time from 117.49 to 89.86 seconds.
Only the benchmark imports the alternative binding.

### Multi-host replay

Repeat the variable-length procedure with the same documents and shared reference cache. Use a fresh folder for each run. The `direct` control only runs at 2N. Compare the plan digest to the corresponding uncompressed run.

```bash
for k in 2 3 4 8 16; do
    modes=(routed zigzag)
    if (( k == 2 )); then modes=(direct routed zigzag); fi
    run_r3_cpu bench_r3.py "$sweep/zstd-$trainers-k-$k" --trainers "$trainers" \
        --rank-processes --four-docs --samples 512 --tokens 524288 --window 150 \
        --zstd --chunks-per-cp "$k" --reference-cache "$sweep/checks" --modes "${modes[@]}"
done
```

Run `uv run --no-sync python "$experiment/bench_zstd_entropy.py"` on a CPU worker to check sensitivity to synthetic entropy. The default generator draws a uniform starting ID and assigns eight **consecutive** uint8 IDs, wrapping at 256. For a single 512K document at CP32, 2N, its 167,772,160 bytes compressed to 46,342,181 bytes. Uniformly sampling eight distinct IDs in random order instead produced 167,776,896 bytes. No compression gain can be assumed for real routing traces.

### Measured zstd cost and distribution

The [zstd receipts](zstd-results.json) use the same packing digests, placement model and 150 s write schedule as the uncompressed runs. Each result is a single observation. Arrows compare uncompressed to compressed. Read times include decompression, assembly, other HTTP columns and hash checks. Effective data volume before compression is 60.49 GiB per mode.

| CP | Cuts | Encoded GiB | Packed GiB | Packed s | Ratio | Zigzag GiB | Zigzag s | Ratio | Put p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2N | 16.71 | 18.80 | 47.24 → 25.18 | 1.88× | 16.71 | 33.13 → 27.14 | 1.22× | 659 → 1977 |
| 32 | 3N | 16.72 | 18.11 | 32.08 → 24.91 | 1.29× | 22.29 | 31.99 → 28.00 | 1.14× | 653 → 2163 |
| 32 | 4N | 16.73 | 17.77 | 32.40 → 24.68 | 1.31× | 16.73 | 32.66 → 25.62 | 1.27× | 670 → 2163 |
| 32 | 8N | 16.76 | 17.28 | 33.09 → 24.81 | 1.33× | 16.76 | 33.98 → 27.01 | 1.26× | 668 → 2314 |
| 32 | 16N | 18.67 | 18.96 | 33.53 → 26.97 | 1.24× | 18.67 | 34.33 → 32.09 | 1.07× | 753 → 2364 |
| 4 | 2N | 16.70 | 18.38 | 33.09 → 38.92 | 0.85× | 16.70 | 34.94 → 41.24 | 0.85× | 850 → 1733 |
| 4 | 3N | 16.70 | 17.82 | 33.79 → 37.91 | 0.89× | 22.27 | 36.16 → 44.48 | 0.81× | 666 → 1671 |
| 4 | 4N | 16.70 | 17.54 | 33.37 → 40.35 | 0.83× | 16.70 | 34.75 → 40.67 | 0.85× | 714 → 1725 |
| 4 | 8N | 16.70 | 17.12 | 34.30 → 39.20 | 0.87× | 16.70 | 36.34 → 42.22 | 0.86× | 726 → 1998 |
| 4 | 16N | 16.71 | 16.92 | 34.51 → 37.61 | 0.92× | 16.71 | 37.06 → 39.26 | 0.94× | 747 → 2103 |

Compression and decoding use summed thread CPU seconds. Decoding includes frame checks and range assembly. Staging is extra traffic during placement. The last column sums time to last publication and a single packed read, excluding process initialization, reference generation and other read modes. The write schedule can hide compression work within the 150 s window.

| CP | Cuts | Encode CPU s | Packed decode CPU s | Zigzag decode CPU s | Metadata MiB | Staged GiB | Last commit s | Commit + packed s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2N | 397.2 | 278.2 | 247.7 | 4.24 | 5.47 | 152.49 | 198.72 → 177.68 |
| 32 | 3N | 409.8 | 268.8 | 306.8 | 6.32 | 5.47 | 152.88 | 183.34 → 177.79 |
| 32 | 4N | 410.5 | 261.1 | 238.3 | 8.40 | 5.47 | 152.95 | 183.53 → 177.63 |
| 32 | 8N | 415.4 | 255.9 | 242.3 | 16.72 | 5.51 | 152.65 | 184.34 → 177.46 |
| 32 | 16N | 448.5 | 252.7 | 246.0 | 33.22 | 6.16 | 153.15 | 184.85 → 180.12 |
| 4 | 2N | 375.3 | 253.0 | 247.4 | 0.60 | 5.59 | 152.41 | 184.66 → 191.33 |
| 4 | 3N | 375.6 | 253.2 | 293.7 | 0.86 | 5.58 | 152.58 | 184.93 → 190.48 |
| 4 | 4N | 381.3 | 256.5 | 249.9 | 1.12 | 5.58 | 152.61 | 184.51 → 192.97 |
| 4 | 8N | 404.2 | 260.1 | 255.5 | 2.16 | 5.48 | 152.71 | 185.53 → 191.92 |
| 4 | 16N | 412.9 | 252.8 | 249.7 | 4.24 | 5.47 | 152.85 | 185.70 → 190.47 |

At CP4, decompression on one trainer outweighed the network savings across all five multipliers. At CP32, four trainers shared that cost. 4N had the lowest observed packed and zigzag read times. 8N had the smallest packed transfer but similar packed time. At 16N the 256K endpoint stored 34.21% of raw bytes compared with 27.75% at 8N. Shorter frames can reduce compression effectiveness. For this synthetic run, retaining 4N instead of 16N also avoids about 25 MiB of descriptors. These comparisons are single trials.

## Sparse weight broadcast simulation

One trainer sends the same 433.6 MiB sparse update to three rollout ranks (local, fast, slow). This uses the approximate update size from the parent experiment. The [directed links and available memory](weight-topology.json) are synthetic. The solver runs offline. The training sync process can replay its schedule.

```bash
PYTHONPATH="$runtime/src" uv run --no-project --script "$experiment/weight_broadcast.py" \
    "$experiment/weight-topology.json" --timeout 1200
```

The metric is time from the first send until the last target has the full update. Each rank has one transmit and one receive port, which may operate concurrently. A transfer occupies both participating ports for the queue delay plus latency plus serialization, rounded up to whole microseconds. Relays receive a complete chunk before forwarding. A rank reserves its buffer from the beginning of reception through its last send. The trainer holds its copy from first to last send. Overlapping chunks sum against capacity minus occupied bytes. Updates drain immediately into a separate inactive model. The budgets exclude persistent model memory. The simulation excludes planning time, application, acknowledgement, retries and contention with other jobs.

* `direct` permits only trainer-to-rollout transfers. The rank-ordered P2P `binomial` tree sends from trainer to local and fast, then from local to slow. Both controls can optimize send order, pipelining and chunk size.
* `Router.broadcast` computes a single-buffer shortest-path tree on independent links, filtering out receivers and relays without enough free space. It assumes the source buffer already exists. Shared prefixes are charged once. This gives a lower bound for the simulation with shared ports.
* The offline CP-SAT solver chooses a tree **per chunk** and jointly schedules transfers under port and memory limits. It searches uniform chunk sizes of 56, 64, 80, 96, 128, 192 and 256 MiB, with a shorter tail. An independent replay checks dependencies, port use, peak bytes and delivery. The [results](weight-results.json) include candidate bounds and winning schedules. All feasible candidates in this run reached a zero optimality gap. Optimality applies to this model and menu only. The timeout is per candidate. Check the reported gap when rerunning.

| Free staging MiB in trainer/local/fast/slow order | Direct ms | Binomial ms | Planned ms | vs binomial | vs direct | Planned chunk MiB | Planned peak MiB in the same order |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 256/256/256/256 | 3950.420 | 538.919 | 379.719 | 1.42× | 10.40× | 56 | 168/168/209.6/168 |
| 128/96/128/64 | 4021.173 | 549.672 | 451.616 | 1.22× | 8.90× | 56 | 112/56/112/56 |
| 64/64/64/64 | 4021.173 | 549.672 | 498.163 | 1.10× | 8.07× | 64 | 64/64/64/64 |

All three algorithms send 1,300.8 MiB over the links. With 256 MiB free on each rank the trainer itself sends 1,300.8 MiB directly, 867.2 MiB in the fixed tree and 643.2 MiB in the planned schedule. In the latter schedule, local and fast each send four chunks to slow. Slow forwards four chunks to fast. The smaller budgets reduce opportunities to pipeline. The relative gains reflect bandwidth, latency and contention together. On symmetric links a fixed tree can already be optimal.

## Four-host CPU integration

Use one private shared directory per strategy. Set `site` to trainer, local, fast or slow on the corresponding host, and start the same strategy on all four hosts. Use the prepared runtime and a CPU PyTorch environment with Gloo. The test loads the actual weight sender base class from the runtime without importing the training package's GPU kernel registry.

```bash
cd "$runtime"
PYTHONPATH="$runtime/src:$runtime/packages/prime-rl-configs/src" uv run --no-sync python \
  "$experiment/bench_weights.py" "$site" "$shared_dir" --strategy broadcast --case limited --shape --repeats 3
```

The [four-host receipts](weight-tcp-results.json) use Mooncake 0.3.10.post2 with 128/96/128/64 MiB free. Each strategy bootstraps a small synthetic checkpoint, checks a synthetic 80K R3 probe and publishes v0, followed by three 433.6 MiB synthetic delta directories. Each version has a distinct tail. The trainer uses `WeightSender.broadcast` and waits for all three receipts. The CPU fixture replaces GPU decoding and application and delays the slow consumer's acknowledgment by 200 ms to check the barrier. The real sync code checks SHA-256, stages the version and publishes atomically. Each rank reports zero live registrations at exit.

| Strategy | Three trainer times (s) | Median (s) |
| --- | --- | ---: |
| Direct fan-out | 7.914, 8.213, 7.987 | 7.987 |
| Rank-order binomial | 4.132, 4.122, 4.650 | 4.132 |
| One shortest-path tree per block | 4.245, 4.355, 3.944 | 4.245 |
| Scheduled trees per chunk | 4.059, 4.215, 3.990 | 4.059 |

Timing spans publication through acknowledgment, including version readiness, hashing, local file I/O and application-level link delay on top of real TCP. The scheduled median is 1.97× faster than direct and 1.018× faster than binomial. The latter timings overlap. Three updates do not establish a reliable win over the fixed tree. These timings cannot be compared directly to the simulator's wire-only makespans.

## Training communication and stable RDMA registrations

The role-local `PRL_R3_CONFIG` accepts optional fields like these. Choose device names from each host's actual topology. This example keeps the fabric's existing traffic class.

```json
{
  "preallocate_source": true,
  "qos": {
    "training_hca": "=mlx5_0:1",
    "trace_devices": "mlx5_1",
    "training_high_priority_stream": true
  }
}
```

* The trainer applies `NCCL_IB_HCA` and `TORCH_NCCL_HIGH_PRIORITY` before distributed setup. High priority applies to NCCL CUDA streams. It cannot order Mooncake's CPU-initiated RDMA requests on the wire. The optional integer pairs `training_tc` / `training_sl` and `trace_tc` / `trace_sl` set `NCCL_IB_TC` / `NCCL_IB_SL` and `MC_IB_TC` / `MC_IB_SL` respectively. TC is 0–255 and SL is 0–15. Check the site's QoS mapping before overriding these. Settings are process-wide, inherited defaults stay in effect for omitted fields. Set them before creating the first communicator or transfer engine. See [PyTorch NCCL environment](https://docs.pytorch.org/docs/main/torch_nccl_environment_variables.html) and [NCCL communicator options](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#ncclconfig-t).
* Configure `trace_devices` on both ends. This passes the device selector to the Mooncake RDMA binding. Check the selected HCA in its startup output, especially with older versions. TCP paths do not use this selector. A positive `qos.read_mib_s` spaces read starts within one consuming pool across worker threads. The first batch can burst and the process count multiplies the aggregate rate. Staging is exempt. A cap can increase total completion time.
* With `preallocate_source` each publisher or relay reserves its entire `capacity_mib` once and registers the region on every configured engine and fabric. Source data is copied in. Acknowledged ranges are coalesced and reused, which keeps remote keys stable. Leave room for temporary arrays and each process's other allocations. A contiguous allocation can fail with fragmented free space. Reader scratch caching remains separate. To opt in for weights, place the same boolean under each participating `ranks` entry. Its registration size is that rank's capacity minus occupied bytes. Use `drain()` at shutdown after all outstanding releases. The default is dynamic registration.

### NCCL credit-return traffic

See the [priority measurements](training/PRIORITY.md). Check the host's global RoCE traffic-class override and actual per-priority byte counters before interpreting TC0 vs TC186. On the tested hosts the global value was 186 even with a process requesting TC0.

Set `qos.training_fifo_tc` (integer 0–255) to select the traffic class for NCCL's small credit-return writes independently of bulk training traffic. Prime-RL applies [NCCL_IB_FIFO_TC](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2297/user-guide/docs/env.html#nccl-ib-fifo-tc) before initializing the default process group. Omitting the key preserves the existing environment. Use only traffic classes configured for the site. TC numbers do not imply a priority ordering. CUDA high-priority streams affect GPU kernel scheduling and [cannot preempt already executing kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#stream-priorities).

For example, on the measured cluster the training allocation supplied TC186. This opt-in comparison pins both kinds of training traffic to 186 and requests TC0 for Mooncake. Apply the trace setting at both endpoints before any Mooncake engine starts.

```json
{
  "qos": {
    "training_high_priority_stream": true,
    "training_tc": 186,
    "training_fifo_tc": 186,
    "trace_tc": 0
  }
}
```

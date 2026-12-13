# Job-wide placement in Mooncake Master

The extension embeds a Python controller in the non-HA C++ master at Mooncake
`v0.3.10.post2` (`e1d6d6f6`). It has a separate authenticated TCP port.
The Store RPC service and its allocator are unchanged. Only external Transfer
Engine pools enrolled in this job participate in the controller. Keep the
stock Python wheel on the workers. The default recipe still uses a local
router when `master` is absent.

## Build and launch

The [Mooncake Master source and build script](../../../../3rdparty/mooncake/) live in this repository. The experiment build script forwards to that directory.

Use a CPU build host with the [Mooncake build dependencies](https://github.com/kvcache-ai/Mooncake/blob/v0.3.10.post2/dependencies.sh),
including CMake, the Python development library, GCC and RDMA development headers.
Run from the Prime-RL checkout. The output directory must be new. Keep the build
tree with the binary for its shared libraries. The script archives pinned sources
without changing the checkout or installing into the system prefix.

```bash
experiment=$PWD/dev/setup/qwen36-r3-rdma
git clone --branch v0.3.10.post2 --recurse-submodules https://github.com/kvcache-ai/Mooncake.git /tmp/mooncake-src
bash 3rdparty/mooncake/build.sh /tmp/mooncake-src /tmp/mooncake-r3
export R3_MASTER_BIN=/tmp/mooncake-r3/build/mooncake-store/src/mooncake_master
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
(umask 077 && head -c 32 /dev/urandom > /private/job/relay.key)
MC_R3_CONFIG=/private/job/master.json "$R3_MASTER_BIN" --rpc_address=192.0.2.4 --port=50051 --metrics_port=9003
```

Use a fresh job secret and a private, isolated network for all endpoints including
the Store RPC and metrics ports. The controller imports only the standard library
and the Prime-RL placement, routing and control modules. The embedded interpreter
must be able to import those modules via `PYTHONPATH`.

Example `master.json` with addresses to replace on the job network

```json
{
  "master": ["192.0.2.4", 24100],
  "secret_file": "/private/job/relay.key",
  "site_bytes": {"fast": 34359738368, "local": 34359738368},
  "links": [
    {"src":"slow","dst":"train","latency_ms":12,"mib_s":128},
    {"src":"slow","dst":"fast","latency_ms":2,"mib_s":1550},
    {"src":"slow","dst":"local","latency_ms":4,"mib_s":1100},
    {"src":"fast","dst":"train","latency_ms":2,"mib_s":1024},
    {"src":"local","dst":"train","latency_ms":0.15,"mib_s":3900},
    {"src":"train","dst":"local","latency_ms":0.15,"mib_s":3900},
    {"src":"train","dst":"fast","latency_ms":2,"mib_s":1024},
    {"src":"train","dst":"slow","latency_ms":12,"mib_s":128},
    {"src":"fast","dst":"slow","latency_ms":2,"mib_s":1550}
  ]
}
```

1. Start the master first. For every [R3 role](../MOONCAKE.md#run-in-training)
   add the same `master` address and `secret_file` to `PRL_R3_CONFIG`. The
   master owns the link table. Set `PRL_NODE_IP` on each worker. Use exactly
   one relay per intermediate site and publish the same `peers` mapping in
   the writer and relay configs. Start relays before writers.
2. Each writer registers its own source pool. One authenticated request per
   sample field submits the actual encoded block lengths and PP destinations.
   A single lock protects the FIFO link estimates and byte ledger. Each block
   reserves its source and all intermediate pools. A full relay is excluded.
   Failure rolls back the entire planning request. Equal paths share a staging
   registration. Source copies stay pinned for recovery and ordinary HTTP reads.
3. Each trainer registers a separate receive pool. After CP/PP slicing, a rank
   sends the exact lengths and candidate sites in one request. The master
   reserves scratch and selects a directly readable source per range from the
   original and last staged copy. A Zstd frame crossing two slices is fetched
   once. Completion releases the scratch reservation. The existing consumer
   barrier and delete path release source and staging reservations.
4. For online weight broadcast, add the same `master` and `secret_file`
   to `PRL_WEIGHT_CONFIG`. Use site names as rank names, include all
   allowed directed weight edges in both configs and omit `plan`. A single
   source requests a tree per version, limited to established peer channels.
   The block shrinks to the smallest available rank budget. Each peer holds
   a reservation for one reusable block until all target digests verify.
   Offline multi-chunk CP-SAT plans remain a separate mode.

## Limits

- `site_bytes` optionally shares a cap across pools (including weights) at
  the same site. Reserve headroom for process memory, idle registration
  caches, compression buffers, Store segments and the bootstrap probe.
  Set `cache_mib=0` for a strict cap on registered R3 buffers. Budgets count
  active payload bytes. They do not sample host free RAM.
- Link costs use configured directed delay, bandwidth and optional queue delay,
  plus virtual serialization reservations. The master has no live link probes.
  The online tree minimizes arrival times under the independent-link model.
  It does not solve the offline multi-window scheduling problem.
- Use one job and one leadership epoch. A stale client, unavailable master,
  exhausted source, missing route or exhausted scratch fails the request.
  No silent fallback occurs. Lost acknowledgments or ambiguous transfers
  can leave reservations pinned. Restart all participants together with fresh
  state after a failure. There is no lease expiry that could recycle a live
  RDMA buffer. A job cannot mix different placement epochs.

## CPU verification

With the master binary and the wheel available, set `R3_MASTER_BIN` and
`PYTHONPATH` as above. Each test launches a private master. Unset
`R3_MASTER_BIN` to exercise the same placement code in process.

```bash
uv run --no-sync python -m pytest -q tests/unit/transports/test_r3p2p_master.py
uv run --no-sync python "$experiment/bench_master.py" --binary "$R3_MASTER_BIN" --compression zstd --multiplier 4
uv run --no-sync python "$experiment/bench_master.py" --binary "$R3_MASTER_BIN" --compression none --multiplier 2
```

The replay needs an 80 GiB CPU host. It runs the actual Writer, Reader and
Mooncake TCP transfer code on loopback, with three source pools, one 1 GiB
relay and four receive pools shared by 32 logical CP ranks. The topology
influences decisions only. This replay does not shape TCP or launch a model.
It shuffles the same 512 synthetic variable-length samples, writes with four
threads, then reads 128 groups of four. Publication time includes synthetic
data generation and hashing. Consumption time includes per-slice verification
and release. Compare these times only within this CPU fixture.

### Measured capacity pressure

[CPU receipts](cpu-results.json) from the patched native master, one run each.
The relay reached its 1 GiB limit to within 32 KiB. Remaining slow-site
chunks stayed at the source and were directly readable.

| Mode | Slow-site chunks staged / total | Unused relay bytes | Publish (s) | Consume (s) | Rank reads (GiB) |
|---|---:|---:|---:|---:|---:|
| Raw 2N | 530 / 10,880 | 10,304 | 52.44 | 35.67 | 60.49 |
| Zstd 4N | 3,780 / 21,760 | 32,133 | 109.76 | 48.71 | 16.73 |

Each run verified all 32,768 independent SHA-256 slices. Master reservations and
worker registrations both returned to zero. Codec and split count both vary
between rows. These observations establish capacity handling and correctness.
They do not isolate compression performance or estimate a WAN speedup.

### Parallel Zstd in the writer

The [worker-count comparison](../zstd-worker-results.json) replays the 512-document
Zstd 4N case twice on the same 20-CPU host. This is a separate allocation from the
capacity experiment above. Use the original writer at `fb7972c4` for the first
command and the parallel writer for the second.

```bash
uv run --no-sync python "$experiment/bench_master.py" --binary "$R3_MASTER_BIN" --compression zstd --multiplier 4
uv run --no-sync python "$experiment/bench_master.py" --binary "$R3_MASTER_BIN" --compression zstd --multiplier 4 --zstd-workers 4
```

| Writer | Publish (s) | Consume (s) | Encoded bytes | Verified slices |
|---|---:|---:|---:|---:|
| One-shot serial compression within each sample | 117.49 | 182.77 | 17,960,525,207 | 32,768 |
| Four shared compression workers per writer | 89.86 | 174.05 | 17,960,525,207 | 32,768 |

There were four concurrent sample producers in both runs and three writer
instances. Parallel encoding with reusable contexts reduced publication time
by 23.5% in this pair. Read code was unchanged. The observed read time varies
across hosts and trials. Both runs released all registrations and tickets.

# NCCL stream and RoCE priority measurements

The three-node run used two 8×H200 FSDP hosts and a third host publishing traces from CPU memory. NCCL and Mooncake shared mlx5_0 port 1 at 400 Gb/s. [Per-run data](priority-results.json) includes the requested settings, rank and node checks, raw timing samples, medians and port deltas. See the [workload and timing definitions](README.md) and [configuration guide](../MOONCAKE.md#nccl-credit-return-traffic).

## Which priority reached the NIC?

The three hosts reported a global RoCE traffic class of **186** in the read-only port setting `/sys/class/infiniband/mlx5_0/tc/1/traffic_class` during the follow-up checks. The [NVIDIA RoCE guide](https://docs.nvidia.com/networking/display/mlnxenv23102131201lts/rdma-over-converged-ethernet-roce.pdf#page=17) describes how a global class can override per-QP settings. The hosts' DCB maps assigned EF (DSCP 46 from 186 >> 2) to priority 5 with strict scheduling and PFC enabled. DSCP 0 mapped to priority 0 with ETS.

With Mooncake requesting TC0 the source port recorded 3.751 TB of priority-5 transmit bytes in run 26 and 3.035 TB in run 27. Priority 0 recorded only 1,288 and 992 transmit bytes respectively. The port counters cover all arms including warmup, so individual NCCL credit messages cannot be identified. We observed no separate bulk traffic classes in this allocation. Switch scheduling was not measured. No NIC configuration was changed.

The high-stream flag controls GPU scheduling independently. All high vs normal comparisons below use the same requested bulk TC within a run. FIFO refers to [NCCL credit-return writes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2297/user-guide/docs/env.html#nccl-ib-fifo-tc). Changing the requested FIFO TC across launches does not establish that it caused the timing differences.

## Equal work under contention

The table reports median E2E seconds over five matched repetitions. Each arm finishes 26 BF16 FSDP optimizer steps and exactly 4,576 reads of 10 MiB each, or 44.6875 GiB. Independent read workers create contention. The completion clock waits for both workloads. Each high-stream win means a lower E2E than the normal group at the same repetition index. The order reverses each repetition. The values below are requested TCs.

| Run | Mooncake | FIFO | Bulk | Normal | High | High wins |
|---|---:|---:|---:|---:|---:|---:|
| 26 | 0 | 186 | 0 | 1.6973 | 1.7189 | 2/5 |
| 26 | 0 | 186 | 186 | 1.7292 | 1.6081 | 4/5 |
| 27 | 0 | 0 | 0 | 1.7013 | 1.6549 | 5/5 |
| 27 | 0 | 0 | 186 | 1.6628 | 1.8225 | 2/5 |
| 30 | 186 | 186 | 0 | 1.6908 | 1.6963 | 2/5 |
| 30 | 186 | 186 | 186 | 1.7725 | 1.6626 | 3/5 |

With bulk TC186, high priority reduced median fixed-work time by 7.0% in run 26 and increased it by 9.6% in run 27. In run 30 it reduced the median by 6.2% with three wins in five pairs. In run 26, the uncapped high-stream group took 1.6081 s. Pacing Mooncake to 65%, 75% and 85% of the 49.00 GB/s standalone rate took 1.6773, 1.6665 and 1.6383 s respectively. None lowered that median. Training time alone can improve as the reader takes longer. For example, at 65% the median training component fell from 1.4941 to 1.4348 s.

## Replay consumed by the optimizer

Both groups requested training bulk and FIFO TC186. Each timed trial streamed eight 524,288-token synthetic documents with 2N sharding (N=16), including R3, top-p, encoder states and candidate logits. The [compact FSDP model](README.md#replay-used-in-the-loss) consumed the inputs and ran eight updates. These measurements do not represent a full Qwen RL run. The publisher clock covers the first put through the final synchronized optimizer step. Each group had six timed repetitions after warmup.

| Run | Requested Mooncake TC | Normal E2E (s) | High E2E (s) | Reduction in median | High wins |
|---|---:|---:|---:|---:|---:|
| 28 | 186 | 1.4997 | 1.4988 | 0.06% | 4/6 |
| 29 | 0 | 1.5586 | 1.5189 | 2.55% | 4/6 |

Across these 12 matched pairs the median of individual relative reductions, computed as 1 − high / normal, was **0.36%**. Individual changes ranged from an 11.52% slowdown to a 6.66% speedup. Keep high stream priority opt-in. These runs do not demonstrate a reliable speedup from changing traffic classes.

All 24 timed replay trials shared an input digest, read 5,540,638,588 bytes per trial and had zero maximum absolute loss difference. Both native Master receipts ended at zero active reservations and zero used bytes. The port setting was captured on all nodes in runs 28–30. Runs 26–27 have counter samples only.

## Reproduction and excluded attempts

Use the [three-node recipe](README.md#reproduce) with each run's parameters from [priority-results.json](priority-results.json) and the [optional port wrapper](README.md#host-startup-and-priority-counters). Verify the expected adapter, GID and site policy. The first attempt (25) timed out on both trainer hosts while the third host was still pulling the image. No data moved in that attempt. We added an arrival barrier outside the timed region and ran cases 26, 27, 28, 29 and 30 in the same allocation. Run 30 used exactly the parameters of 25. All five successful cases are included. Each has three successful host exits. Generate the report with the following command from the shared run directory.

```bash
python3 summarize.py . 26 27 28 29 30 > priority-results.json
```

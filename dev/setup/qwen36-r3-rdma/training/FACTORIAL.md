# Network port isolation and NCCL stream priority on the same H200 hosts

[Trial data and counters](factorial-results.json) · [Reproduction](README.md#cross-adapter-layout-with-nccl-stream-priority) · [Paired comparison](factorial.py)

**Port isolation worked. The fastest configuration depended on the workload.** Compared with eight shared ports and normal priority, isolation alone reduced median replay time by 1.19%, high priority alone by 0.71%, and both together by 2.52%. The gap between the two individual changes was about 7 ms per eight updates. Replay rankings were sensitive to launch order and the first timed pair. For sustained reads, eight shared ports with high priority gave the shortest median step. No combination improved fixed-volume completion materially.

## Four combinations

| Training ports | NCCL stream | Replay E2E (s) | Solo (ms/step) | Loaded (ms/step) | Fixed 44.6875 GiB E2E (s) |
|---:|---|---:|---:|---:|---:|
| 8 | Normal | 1.4429 | 13.630 | 13.879 | 0.98224 |
| 8 | High | 1.4326 | 13.622 | 13.664 | 0.98229 |
| 7 | Normal | 1.4257 | 13.485 | 13.849 | 0.98223 |
| 7 | High | 1.4064 | 13.562 | 13.831 | 0.98234 |

Times are medians of individual trials, pooled across two launches per layout. Lower is better. Each cell contains 12 replay trials and 8 trials of each stress workload. The solo and loaded columns measure the slowest rank's mean step time. Continuous reads stop with training, so their byte counts vary. The fixed-volume clock ends when training and all 4,576 reads have both finished.

### Replay with optimizer updates

The publisher starts the timer just before the first `Writer.put` and stops it after notification of the eighth synchronized SGD step. Eight synthetic 524,288-token documents per trial, each with uncompressed 2N replay (32 chunks for 16 ranks), go through the native Master, the Prime-RL writer and reader, CPU prefetch, RDMA, GPU transfer, forward and backward. The compact BF16 FSDP model uses routed expert IDs, top-p support, candidate logits and encoder states in its loss path. The experiment excludes sample generation and model setup. It covers the training path with synthetic inputs and a compact model. Full rollout generation and a production-scale RL job are outside its scope.

The shared layout ran first and last (41, 44), with isolated ports in between (42, 43). Each launch timed six pairs with both execution orders. The two launches per layout limit how well we can distinguish port effects from drift. At normal priority isolation was faster in 42 vs 41 and slower in 43 vs 44. At high priority isolation won both comparisons, by 64.6 ms and 1.6 ms.

| Training ports | Launch | Normal (s) | High (s) |
|---|---:|---:|---:|
| 8 | 41 | 1.4971 | 1.4710 |
| 7 | 42 | 1.4257 | 1.4064 |
| 7 | 43 | 1.4968 | 1.4008 |
| 8 | 44 | 1.4005 | 1.4024 |

High priority won 6/12 pairs on shared ports and 8/12 on isolated ports. The median within-pair time reductions were −0.56% and +2.63% respectively. These compare adjacent timings within each repetition. Ratios of pooled medians answer a different question and give +0.71% and +1.35%.

The first timed 2N trial always used the normal stream after both 4N warmups. As a post hoc sensitivity check, excluding the first **pair** of every launch leaves 10 trials per cell. Shared normal/high then take 1.4150/1.4508 s and isolated normal/high 1.4085/1.4088 s. The combined advantage over shared normal falls from 2.52% to 0.44%. The table above includes all timed pairs.

### Traffic under load

These trials run 26 FSDP steps while a separate CPU reader per rank fetches 10 MiB R3 slices with CRC checks. The loaded and fixed reads run independently of the loss.

With continuous reads at a median 49.00 GB/s across 32 trials, shared ports with high priority reduced median step time by 1.55% against shared normal, winning 6/8 pairs. Isolation alone reduced it by 0.22% and both changes together by 0.35%. The high-priority effect on shared ports varied from 0.17% slower in launch 46 to 4.28% faster in 47. On isolated ports it won 4/8 pairs.

For the 32 fixed trials, all 26-step training intervals finished before the reads. Even the longest training time (0.691 s) was shorter than the shortest read interval (0.979 s). The four median completion times span about 0.10 ms. Higher training priority has little room to change the completion time when transfers finish last.

## Controls and checks

All eight launches used a single allocation of three H200 SXM 141 GB hosts. Two hosts each kept all eight GPUs training. The third served host memory. All three had eight 400 Gb/s RoCE ports for this experiment. Mooncake always used `mlx5_7`. NCCL used ports 0–7 or 0–6. The global high-priority override was off. Each launch created separate NCCL process groups with `is_high_priority_stream` false and true and identical training traffic class requests. NCCL bulk and FIFO requested 186, Mooncake requested 0. The comparison varies CUDA stream priority and port selection. It does not establish a switch scheduling policy.

- All 24 launcher exits succeeded. Each host kept the same launcher ID across runs 41–48. The job completed successfully.
- All 48 timed replay trials shared one input digest and each read 5,540,638,588 bytes. Within each launch, the maximum absolute loss difference was zero. Mean loss was 0.000923688 with eight ports and 0.000923814 with seven, a difference of 1.26 × 10⁻⁷. Each of the four Master instances finished with zero active reservations and zero bytes in use.
- In eight isolated training-only probe intervals across both trainers and priorities, port 7 transmitted zero bytes. In the eight shared probes it transmitted about 1.60 GB each. Every selected training port transmitted at least 1.60 GB. In read-only probes port 7 received 49.74–49.77 GB per trainer, while each of ports 0–6 received at most 19,108 bytes. These are host counter deltas, including protocol overhead and any unrelated traffic.

To reproduce the summary, run `python3 factorial.py factorial-results.json`. The three random worker IDs in each receipt identify the persistent launcher processes and contain no host or network addresses.

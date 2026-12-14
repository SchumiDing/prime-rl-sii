# One Mooncake port and seven NCCL ports

**Result.** Reserving one port for Mooncake isolated traffic on both trainers. Sustained-load step time fell 1.99% versus eight shared ports. Replay E2E changed by +0.21%, with no consistent gain.

Two hosts each trained on all eight H200s. A third host published traces from CPU memory over one 400 Gb/s RoCE port. All three showed NV18 connectivity for every GPU pair. The experiment changed the ports available for inter-host training. It kept the same GPUs, FSDP rank count, GID, stream priority and model throughout.

[Configuration and reproduction](README.md#dedicated-mooncake-adapter-with-seven-training-adapters) · [Timings, per-port counters and exit receipts](rail-results.json)

## Isolation check

Mooncake always used mlx5_7. The table shows how many bytes went through that port on each trainer during the two separate probe intervals. Training-only TX counts outbound traffic for 26 steps. Read-only RX counts a two-second Mooncake read probe. Decimal GB and GB/s are used for port data.

| Run | NCCL ports | Layout | Training TX on port 7, GB (host A / B) | Read RX on port 7, GB (A / B) |
|---|---|---|---:|---:|
| 31 | 0–7 | Eight shared | 1.602 / 1.600 | 49.700 / 49.785 |
| 32 | 0–6 | Seven dedicated + one Mooncake | **0 / 0** | 49.732 / 49.785 |
| 33 | 0–5, 7 | Seven shared | 1.790 / 1.786 | 49.721 / 49.806 |

In run 32, training alone sent 1.786–1.943 GB on each of the seven selected ports and zero bytes on port 7 on both trainers. Both RX deltas on port 7 were also zero. During the separate read probe, the other seven ports together received only 22,172 and 21,836 bytes per trainer. Host counters include coordination and protocol traffic. The seven-port control swaps which interface participates in NCCL, keeping its port count fixed.

## Fixed bytes and sustained load

Each stress run alternated eight repetitions of three conditions using the same warmed FSDP group. The continuous reader stops when training finishes. The fixed trial waits for both 26 training steps and 286 reads per rank (16 ranks × 10 MiB × 286 = 44.6875 GiB). Background reads are CRC checked and independent of training. All values are medians.

| Layout | Solo ms/step | Continuous ms/step | Continuous GB/s | Fixed training s | Fixed read s | Fixed E2E s |
|---|---:|---:|---:|---:|---:|---:|
| Eight shared | 13.443 | 13.912 | 48.99 | 0.3501 | 0.9791 | 0.98236 |
| Seven dedicated + one Mooncake | 13.327 | 13.636 | 48.99 | 0.3498 | 0.9791 | 0.98232 |
| Seven shared | 13.415 | 13.811 | 48.99 | 0.3588 | 0.9791 | 0.98225 |

Reserving one port did not measurably slow solo training here. Under sustained reads, the split lowered median step time by 1.99% versus eight shared and 1.27% versus seven shared. In the fixed test the data transfer outlasted training by over 0.6 s. All three E2E medians were within 0.12 ms. The full eight-port baseline already carried about 49 GB/s from the publisher. These timings describe this compact workload on this fabric.

## Training on the published traces

Each trial uses [the compact FSDP fixture](README.md#replay-used-in-the-loss) with 16 ranks, 2N chunking, no compression, the native Master and a pre-registered 6 GiB source pool. The model consumes R3, top-p support, BF16 encoder states and candidate logits in eight optimizer updates on eight synthetic 524,288-token documents. E2E runs from the first publication to notification of final trainer synchronization. It includes data movement, decoding and computation. Input generation, initial registration, model construction and final validation are outside the timer. The measured workload does not include full Qwen attention or live rollout generation.

Each launch includes one warmup and six timed trials. The order was eight shared (34), seven dedicated (35), seven shared (36), seven dedicated (37), eight shared (38). The table pools individual trials by layout. Publication and training overlap. Stall is the largest accumulated wait for prefetched input among ranks in each trial.

| Layout | Trials | E2E median (s) | E2E range (s) | Publication (s) | Stall (s) |
|---|---:|---:|---:|---:|---:|
| Eight shared | 12 | 1.3792 | 1.3498–1.8522 | 0.8330 | 0.2541 |
| Seven dedicated + one Mooncake | 12 | 1.3821 | 1.3498–1.5859 | 0.8241 | 0.2524 |
| Seven shared | 6 | 1.3916 | 1.3752–1.4902 | 0.8274 | 0.2580 |

The split took 2.93 ms longer than eight shared (+0.21%) and 9.52 ms less than seven shared (−0.68%). Even the direction changed across the two comparisons with eight shared. The split led by 9.91 ms in runs 34–35 and trailed by 8.78 ms in runs 37–38. The measurements support port isolation with little change in replay E2E. They do not establish an end-to-end speedup. Keep the split optional when running this workload.

All 30 timed replay trials had the same rank-ordered input digest and read 5,540,638,588 bytes each. Within each launch the maximum absolute step-loss difference was zero. Across layouts the reported mean losses spanned 3.46 × 10⁻⁷. All five native Master receipts ended with zero active reservations and zero used bytes. All 24 host exit codes were zero. The 102 timed observations exclude probes and warmups.

## Reproduce

Use the [dedicated adapter instructions](README.md#dedicated-mooncake-adapter-with-seven-training-adapters) and supply the corresponding run's `params` from `rail-results.json` with the three host addresses. Use a new batch directory per run. After all three launchers finish each run, aggregate the small receipts in the shared workspace.

```bash
python3 summarize.py . 31 32 33 34 35 36 37 38 > rail-results.json
```

For each replay layout concatenate the `groups.raw2N.e2e_s_samples` lists from its runs and take the median over individual trials. Use the same calculation on `write_s_samples` and `stall_s_samples` for the other columns.

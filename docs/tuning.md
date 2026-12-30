# Tuning the 35B decoder

Use the [pinned file](benchmarks.md#pinned-inputs), AC power and the [same memory and workload guards](benchmarks.md#memory-budget-for-new-runs) throughout. These measurements isolate changes within Spillway. The diagnostic reports full model steps per second before argmax. Measure generated tokens separately. Any fresh llama.cpp comparison needs a new side-by-side run with the same inputs and limits.

## Split large Q8 projections by row

The [private cache pilot](routing.md#private-capacity-pilot) reduced routed time but left about 35 ms per step in attention. Split Q8 matrices of at least 4 MiB across six workers, using one packed activation and disjoint output rows. Each worker keeps the original floating-point reduction order within a row. Small control and shared-expert matrices stay serial.

The [two pairs](results/rows-1280.json) used the same 1,280 private slots, speculative reads, independent expert dispatch and Metal vocabulary projection. The serial build is the expansion baseline at `a411701`. The candidate splits the large rows. Both use a release build of `spillway-moe` with `--profile-overlap`. Use `python3 -m bench.profile code overlap --slots 1280` after building that target in `build/context`. Repeat on prose with the order reversed. Validate all 64 predictions and 2,560 ordered routes per run against the CPU reference. Check that both modes issued identical demand and speculative work on each step.

| Trace | First | Serial steps/s | Six workers steps/s | Change | Attention ms, serial / six | Routed ms, serial / six |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Code | Six workers | 7.92 | 9.09 | +14.9% | 40.25 / 17.64 | 69.67 / 76.00 |
| Prose | Serial | 8.65 | 9.57 | +10.6% | 34.16 / 17.64 | 65.70 / 70.87 |

All four processes recorded normal pressure, zero swap growth and at most 4.13 GB peak RSS. The peak host estimate was 14.13 GB. Each speed uses all 49 code or 48 prose suffix steps. There was one comparison per trace. Faster attention also shortened the time available to prefetch. The combined read and expert stage grew by 5–6 ms and now accounts for about 68–69% of each step. The overall gain is smaller than the change in the attention stage alone.

## Private pool boundary with six workers

The first test above 1,280 slots selected 1,664 slots, or 3.16 GB of payload, from 11.74 GB of starting host use. It [stopped during code](results/rows-1664-stop.json) after 271.81 MiB of system swap growth at warning pressure. Peak host use reached 15.27 GB and process RSS reached 4.56 GB. The guard confirmed exit in 106 ms. No speed is reported. Preflight headroom alone cannot predict reclaim or compression on this Mac. Hold the next kernel experiments at the 1,280 slots that completed both traces.

A later [1,280-slot run](results/split-1280-stop.json) also hit the swap guard. The parallel-read candidate started at 11.22 GB of host use with normal pressure. Pressure rose to warning and swap grew 256.875 MiB. The process exited in 114 ms. The control never started, so there is no timing pair. The 1,280-slot setting is conditional on available memory, even when the starting host estimate is lower than in a previous successful run.

## Compare an overlap build with llama.cpp

Build the [reference drivers](benchmarks.md) and [conversation tools](long.md) first. Then run `sh bench/build_overlap.sh`. The new drivers live under `build/tuned` to keep the original barrier executables intact. Pass the same slot count and use the same placement for both orders of each comparison.

```sh
python3 -m bench.pairs code 768 native --overlap
python3 -m bench.pairs code 768 reference --overlap
python3 -m bench.pairs code 768 native --overlap --metal-layers 12
python3 -m bench.long orchard 0 128 reference --overlap --slots 768
```

The examples use 768 total Spillway slots, four reserved for prediction. The reference uses its own memory management under the same physical limit. In the short test both processes perform an untimed warmup, clear the context, then consume the same 64 inputs. A valid pair requires 64 identical greedy choices, complete memory records and placement evidence for Metal. The timed suffix includes argmax. The conversation test generates each reply independently and checks every output ID before reporting a ratio.

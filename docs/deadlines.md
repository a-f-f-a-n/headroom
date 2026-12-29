# Where timely starts went · M45

Run `python -m benchmarks.analysis.deadlines` to recompute [the class breakdown](../experiments/deadlines.csv) from four checksum-verified T4 archives. The 6 and 24 requests/s tests use different seed sets. Each nominal rate has five paired runs of 96 parcel lookups per policy. Each class uses its original deadlines.

| Offered rate | Policy | Short first token | Long first token | Only TPOT failed | All passed |
|---:|---|---:|---:|---:|---:|
| 6 | FCFS | 217/217 | 263/263 | 94 | 386 |
| 6 | v2 | 216/217 | 263/263 | 94 | 385 |
| 24 | FCFS | 46/255 | 88/225 | 134 | 0 |
| 24 | v2 | 179/255 | 80/225 | 256 | 3 |

At high load the net gain of 125 timely starts hides opposing changes of +133 short and −8 long. All 255 short v2 requests failed the per-token target. The three full timing passes were long lookups. At six requests/s the extra v2 miss beyond the 94 sole TPOT misses failed more than one check. Stock passed 188 short and 198 long, v2 passed 190 short and 195 long. Timing success excludes answer correctness here. See [strict format results](campaign.md).

Only TPOT failed means a complete answer met every other applicable deadline. Dropping that check in scoring would recover 256 v2 passes at high load. Changing scheduling could also change other timings and answers, so this count cannot predict an intervention's gain. Median per-request maximum gaps between stream deliveries were 368 ms stock vs 366 ms v2 at 24 requests/s and 174 vs 171 ms at six. Gaps use observed delivery chunks and exclude startup. A single delivery has zero observed internal gaps. These data cannot separate GPU execution, queueing and host buffering.

The CSV also includes four small mixed traffic probes and the 4B pressure trial. In the latter only seven of 24 answers per policy completed, and none met the first-token target. Neither correcting generation pace alone nor extrapolating from parcel retrieval resolves the three-class question.

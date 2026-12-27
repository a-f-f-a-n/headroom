# Guarded v4 expansion protocol

Baseline commit 5f3f971 retains the earlier v4. Keep the 801–808 paired hardware comparison isolated. The [existing pass conditions](guarded_protocol.md) remain in force. Compare CPU policies on matched inputs and separate development replays from new stress tests. Stock hardware FCFS and a simulated FCFS policy are different controls.

The primary CPU question is whether projecting memory demand reduces wasted work without losing timely responses. Count all failures and separately report long-document, short-question and reasoning outcomes, first visible answers, streaming pace, cache pressure and planner cost. Use seeds 910–912, the two T4 roofline profiles, two cache sizes and interleaved reasoning, documents, chat and shared prefixes. Include Azure and BurstGPT timing samples. Keep generation quality separate. Compare FCFS, Nested WAIT, PASCAL phase and Cascade budget adaptations, v2 and guarded v4. Check v4 with growth prediction disabled.

Screen rates 2, 4, 6, 8, 12 and 16 on extended parcel streams. A rate passes only if each window passes 90% of arrivals, has no failed requests and its unfinished population grows by at most one during the middle half. Report the highest contiguous passing rate. This proxy cannot certify sustainable production capacity. Keep every rate even when it fails.

Research targets are +25% timely throughput, first-token P95 within 10% of v2, 50% fewer preemptions and recomputed tokens under pressure, +20 percentage points reasoning deadline attainment, no accuracy loss and under 1% scheduling overhead. Report failures to meet these goals. Keep original generation and deadline budgets for core comparisons. Treat model-size transfer, precision, speculation and thinking limits as separate controls.

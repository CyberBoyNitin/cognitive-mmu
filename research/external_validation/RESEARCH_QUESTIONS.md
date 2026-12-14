# Research Questions

| RQ | Question | Experiment | Falsification |
|---|---|---|---|
| RQ1 | Does CMMU retrieve relevant information accurately across long/multi-session tasks? | A | No recall/MRR gain over baselines at equal budget |
| RQ2 | Does it reduce active context without hurting answer quality? | B | No token reduction or accuracy loss |
| RQ3 | Can it identify outdated/conflicting/unsupported memories? | C | No improvement in detection metrics |
| RQ4 | Does predictive paging justify its overhead? | D | Prefetch adds latency without reducing faults/time |
| RQ5 | Does adaptive caching beat simpler policies? | E | No hit-rate/eviction improvement |
| RQ6 | What are the resource trade-offs? | All | Quantify; no assumed efficiency |
| RQ7 | Do results hold on external datasets? | A/C with public subsets | Effects vanish outside synthetic data |
| RQ8 | Does it help a real LLM application? | F | No gain over summary baseline |

No positive answer is assumed. Negative results are recorded and reported.

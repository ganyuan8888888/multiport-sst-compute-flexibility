# Result tables

These UTF-8 CSVs are the English editions of the issued numerical tables. The [table builder](../../case_studies/validation/manuscript_tables.py) reads the primary records. Each table's input files are registered in the [source index](../../metadata/table_sources.json).

| Table | Quantity and population |
|---|---|
| [R1](R1.csv) | Eight validation rows for GPU workload power, converter power transfer, current, voltage, frequency response, loss and junction temperature. Frequency-response magnitude and phase share a row. |
| [R2](R2.csv) | Six spectral cases. Internal loss differences, the analytical upper bound, the ideal compensation floor and the constrained residual are reported in mW. |
| [R3](R3.csv) | Six initial states. Each is evaluated on 64 discrete disturbance paths. Paired entries give the initial and controlled margins and on-time path counts. The clearance-time column reports the controlled median and worst time. |
| [R4](R4.csv) | Five system sizes or partition resolutions. The reference point population, certified cells, directional error, false admissions and offline / online timings are retained. |
| [R5](R5.csv) | Fifteen normal-operation metrics for M1–M4. The M4 schedule is `M4VoltageExchange`. The complete online optimization time is the 95th percentile of the three registered repetitions. The electricity and operating accounts use the issued daily schedule. |
| [R6](R6.csv) | Ten recovery metrics across 18 contingencies for each method. The M4 pre-fault schedule is `M4RoutedRegulatedGrid`. Work recovered by the deadline is a fraction of initial computational work. Unfinished missions enter the recovery-time mean at the 1,800 s deadline. |
| [R7](R7.csv) | Four methods on the 32 registered device and communication perturbations. Rows follow M1, M2, M3, M4. The four columns report safety violation rate, recovery success rate, median cost and 95th-percentile solution time. The registered safety event is the union of electrical violations and overdue work. |

Running `python reproduce.py tables` generates these files under `build/tables/`. The result tables and observation groups have separate numbering systems.


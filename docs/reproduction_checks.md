# Release verification

The following checks were run while preparing the English repository. They identify the specific layers exercised and the reference used for each comparison.

| Check | Evidence |
|---|---|
| Frozen numerical records | All 224 registered result files passed their byte-count and SHA-256 checks. The 80 observation manifests resolved to the registered numerical records or checksum-pinned upstream inputs. |
| Tables | R1–R7 were rebuilt from numerical records using an isolated Python 3.9 environment. All numerical fields on the 54 published rows agreed with the issued tables, including precision, inequalities and paired values. |
| Converter prototype | The Python bench evaluated 16 terminal-power measurements. MAE was 39.2999 W, RMSE was 53.3652 W and relative error was 4.2028%. |
| Workload and device validation | Recomputing the R1 validation ledger exercised the nine underlying measurements, including the separately evaluated amplitude and phase of the frequency response. |
| Domain certification | The R4 checker recomputed the admitted and reference counts from the primary point ledgers for all five resolutions. |
| Normal dispatch meter | The R5 meter cross-checked the issued schedules, per-request service, day accounts and complete optimization clocks. The admitted M4 schedule had a daily cost of 199.204224 USD. |
| Fault recovery | The R6 replay evaluated 18 contingencies for each of the four methods. The regenerated event and trajectory records contained 72 cases and 8,640 time records. The four summary rows were checked against the stored result. |
| Native derivatives | CasADi regenerated the C source, a C compiler produced a loadable shared library, and the value, Jacobian and weighted Hessian agreed with the symbolic functions at the verification operating point. |
| Simscape | MATLAB R2025a rebuilt the switched plant and reran the 25, 50 and 100 ns integrations. The resulting four-winding records contained 8,001, 4,001 and 2,001 time samples respectively. All three output CSVs matched the archived waveforms byte for byte. |

The primary checks use `python reproduce.py verify`, `bench` and `tables`. Additional checks used `module r1_validation_scores`, `module r4_partition_checks`, `module normal_meter`, `module source_server_frequency`, `module build_derivatives`, `experiment r6` and `simscape switched`. Detailed study stages start from the registered computational records installed by `prepare`.

The tests reuse the published inputs, including the historical timing observations. Times in the reference tables belong to the original runs. This verification exercised the specified model and replay stages. A new solve of the entire optimization and uncertainty campaign is a separate experiment.


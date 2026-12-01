# Numerical case studies

The case studies construct workload admissions and operating conditions, solve controllers M1–M4, and pass the resulting trajectories to the shared simulation platform. The stable command interface is `python reproduce.py experiment STUDY`. Detailed computational stages can also be invoked using `python reproduce.py module MODULE_NAME`.

| Study | Source directory | Inputs and result |
|---|---|---|
| `inputs` | [Workload and inputs](workload_and_inputs) | Public H100/B200 telemetry, inference demand and task traces form the matched workload inputs. |
| `r1` | [Workload mapping](workload_and_inputs), [validation](validation) | Fits power mappings and evaluates held-out workload, converter and thermal measurements. |
| `r2-r3` | [Validation](validation), [fault recovery](fault_recovery) | Spectral difference bounds, constrained compensation and the forward checks for finite recovery branches. |
| `r4` | [Flexibility domains](flexibility_domains) | Constructs and evaluates adaptive region certificates and directional support errors. |
| `r5` | [Dispatch and control](dispatch_and_control) | Produces normal operating schedules, request-level service, grid and device metrics, bills and measured solution times. |
| `r6` | [Fault recovery](fault_recovery) | Replays pre-fault preparations and post-fault service across three ports and six outage instants. |
| `r7` | [Robustness](robustness) | Evaluates paired daily inputs and component / communication perturbations, including the registered 32-event cohort. |
| `feeder` | [Multiphase power flow](../simulation_platform/network_and_compute/multiphase_powerflow.py) | Runs the external feeder model on the SMART-DS input files. |
| `panel-observations` | [Panel observation driver](validation/table_panel_runs.py) | Recomputes the registered physical data arrays for the 80 registered numerical observations. |

## Operating data

Use `python reproduce.py fetch all` to install the original inputs. For replay of the detailed computational stages, install the numerical supplement with `python reproduce.py prepare --supplement /path/to/supplementary-calculation-records.zip`. Its [record inventory](../metadata/supplementary_records.csv) lists every expected member. The command verifies each file before installation. The supplementary archive includes upstream computational states used by later studies, such as derived schedules, power-flow witnesses and calibration fits.

Study outputs are written under `build/run/results/`. A fresh `SST_OUTPUT_DIR` selects a new working directory and allows experiments to run independently. The working directory is preserved between commands. Use a new output directory to start again from the issued records.

The [source catalogue](../metadata/source_files.csv) lists every included source file and its scientific component. The [table source index](../metadata/table_sources.json) identifies the evidence used for each published table.


# Data and provenance

| Resource | Content | How to obtain it |
|---|---|---|
| Study configurations | Method definitions, issued baseline actions, common comparison conditions and the R7 safety protocol. | The four JSON files in this directory. |
| Publication records | Numerical inputs to the seven result tables and 80 scientific observations, plus common schedules and plant replay inputs. | Included under [results](../results). The [record index](../metadata/record_index.csv) identifies the size, SHA-256 digest and use of each registered file. |
| Upstream inputs | 51 original source files. | Download the [47-file public archive](https://github.com/ganyuan8888888/multiport-sst-compute-flexibility/releases/download/v1.0.0/upstream-inputs-public.zip), extract it into `data/`, then run `python reproduce.py fetch all` to retrieve the four publisher-hosted files and check the complete input set. The [source manifest](../metadata/upstream_sources.json) and [attribution record](../docs/upstream_attribution.md) identify the sources. |
| Computational supplement | 1,462 intermediate records for detailed experiments, including derived schedules, historical operating days, recovery trials and verification records. | Download the [computational supplement](https://github.com/ganyuan8888888/multiport-sst-compute-flexibility/releases/download/v1.0.0/supplementary-calculation-records.zip) and run `python reproduce.py prepare --supplement /path/to/supplementary-calculation-records.zip`. The [supplement index](../metadata/supplementary_records.csv) lists its contents. |

## External datasets

| Input | Scientific use |
|---|---|
| Figshare H100 and B200 workload telemetry | Node-level power and activity counters for calibration and held-out validation. |
| Azure inference traces and Alibaba task traces | Request timing and task scheduling inputs. |
| MLPerf Inference H100 and B200 records | Reference performance for the computing platform. |
| MATPOWER 33-bus case and SMART-DS feeder models and load profiles | Distribution-network operating points, background demand and voltage replay. |
| CAISO market records | Day-ahead prices and historical price variation. |
| Wolfspeed device data | Manufacturer reference curves for switching loss. |

For experiments that use only the reference feeder case and four time-series profiles, install those five files with `python reproduce.py fetch profiles`. Set `SST_DATA_DIR` to store upstream downloads on another volume. The study protocols in the repository remain the source of the experimental settings. Several source hosts serve evolving branches. The installer checks SHA-256 values and reports a mismatch if an upstream object changes. The offline mirror supports exact reconstruction of the registered input set. Archive sizes and digests are listed in the [release asset index](../metadata/release_assets.csv).

## Record conventions

- `CSV` files store column names, event identifiers and dimensional quantities. `Parquet` preserves larger request-level and measurement records.
- `NPZ` files contain named numerical arrays. `MAT` files supply MATLAB/Simscape replay signals. JSON files hold protocols, model settings or selections.
- The dispatch day contains 288 five-minute slots. Event replays use seconds, minutes or carrier time as identified by their columns. Per-slot electrical power is in kW or kvar where stated. Energy totals are in kWh. Converter waveform records may use W, A or V. Temperature is in degrees Celsius and costs are in USD.
- A method identifier (M1–M4) describes the controller. A schedule identifier describes a particular issued realization. Event keys include the failed port and the fault time. An out-of-sample comparison pairs methods by sample identifier.

Follow [the table-to-record index](../metadata/table_sources.json) for table reproduction, or [the observation index](../metadata/observation_index.csv) to locate the inputs for any of the 80 numerical observations. The [table manifest](../metadata/table_files.csv) records the checksums of the seven issued tables.


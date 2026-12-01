# Multiport solid-state transformer flexibility for AI data centers

Research software and numerical records for a study of how workload placement, battery control and converter operating limits affect grid flexibility and post-fault service recovery. The physical system comprises a grid interface and three computing ports, A, B and C. The repository includes Python experiments, two MATLAB/Simscape plants, the numerical data underlying 80 observations and seven result tables.

## Repository guide

| Directory | What to find there |
|---|---|
| [Simulation platform](simulation_platform/README.md) | Electrical, electrothermal, network and compute models. Start here to inspect the physical equations or replay a control signal. |
| [Case studies](case_studies/README.md) | Workload construction, M1–M4 scheduling, fault restoration, certified flexibility regions, out-of-sample experiments and numerical validation. |
| [Input data](data/README.md) | Sources, download instructions, experimental protocols and file conventions. |
| [Numerical records](metadata/record_index.csv) | Reference schedules, trajectories, measurements and model-validation records used by the publication. Each row has a file size, digest and intended use. |
| [Observation data](metadata/observation_index.csv) | An index of 80 numerical observations across 20 groups. Each entry links to its input files and their checksums. |
| [Result tables](publication/tables/README.md) | Tables R1–R7, with English headings, units and links to calculation inputs. |
| [Source statistics](docs/code_statistics.md) | Authored lines by component and language, generated C code and model assets. |
| [Reproduction checks](docs/reproduction_checks.md) | Data, case-study, compiled-kernel and Simscape tests performed on the release. |

## Reproduce the numerical tables

The tested Python environment is CPython 3.9 with the versions in `requirements.txt`. Use an isolated environment or create one with `conda env create -f environment.yml`. Run the following commands from the repository root with that environment active.

```sh
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py tables
python reproduce.py bench
```

`verify` checks the frozen numerical records, upstream input registrations and observation source mappings. It regenerates the seven tables and compares their contents byte for byte with the reference CSVs. `tables` places a fresh copy in `build/tables/`. `bench` evaluates analytical port-power predictions against 16 published prototype measurements. These commands work with the repository alone.

## Install the experiment data

Download the [public input archive](https://github.com/ganyuan8888888/multiport-sst-compute-flexibility/releases/download/v1.0.0/upstream-inputs-public.zip) and the [computational supplement](https://github.com/ganyuan8888888/multiport-sst-compute-flexibility/releases/download/v1.0.0/supplementary-calculation-records.zip). The first archive contains 47 upstream files, including the original market-price snapshot. The second contains 1,462 study-generated intermediate records. From the repository root, run the following commands with the paths to your downloads.

```sh
python -m zipfile -e /path/to/upstream-inputs-public.zip data
python reproduce.py fetch all
python reproduce.py prepare --supplement /path/to/supplementary-calculation-records.zip
```

The installer retrieves the remaining four files from their publishers and checks all 51 inputs against the [source manifest](metadata/upstream_sources.json). With an existing, complete offline mirror, use `python reproduce.py fetch all --archive /path/to/upstream-inputs.zip`. The [data guide](data/README.md) and [source attributions](docs/upstream_attribution.md) describe the datasets.

## Run an experiment or a plant

```sh
python reproduce.py module r4_partition_checks
python reproduce.py simscape switched
python reproduce.py experiment r6
python reproduce.py run-tables
```

`prepare` seeds a working directory under `build/run/` from the reference records. The optional supplement contains archived prerequisites and intermediate states for detailed studies. An experiment replaces its own outputs in that working directory. `run-tables` reports the current contents of that directory in `build/run-tables/`. This permits one study to be rerun while other tables continue to use their registered reference records. The exact stage names and software requirements are documented in the platform and case-study guides.

Use `python reproduce.py --help` for the command list.

## Method definitions

| Method | Decision model in this study |
|---|---|
| M1 | Risk-aware workload and battery coordination with aggregate power feedback. |
| M2 | Reactive restoration through time shifting, spatial migration and surviving network resources. |
| M3 | Multiport electrical dynamics, spectral interactions and electrothermal history in normal dispatch. |
| M4 | The M3 normal-state dynamics with pre-fault constraints derived from post-fault recovery requirements. |

The [controller guide](docs/methods.md) links each decision model to its source files. The [method definitions](data/baseline_method_sources.json) record the two reference papers, the mechanisms retained, and the scope of each case-study implementation.

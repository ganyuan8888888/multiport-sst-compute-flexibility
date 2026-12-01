# Source code inventory

## By section

| Section | Files | Source lines | Comment / doc lines | Blank lines | Physical lines |
|---|---:|---:|---:|---:|---:|
| Simulation platform | 43 | 5,600 | 254 | 637 | 6,491 |
| Case studies | 197 | 22,042 | 1,131 | 1,873 | 25,046 |
| Reproduction and repository utilities | 4 | 395 | 8 | 31 | 434 |
| Total | 244 | 28,037 | 1,393 | 2,541 | 31,971 |

## By scientific component

| Component | Files | Source lines | Comment / doc lines | Blank lines | Physical lines |
|---|---:|---:|---:|---:|---:|
| Multiport electrical dynamics | 17 | 2,453 | 108 | 288 | 2,849 |
| Device loss, heat transport and fatigue | 8 | 886 | 39 | 105 | 1,030 |
| Feeder, compute fabric and checkpoints | 7 | 1,418 | 64 | 173 | 1,655 |
| Time-domain replay and identification | 5 | 605 | 30 | 71 | 706 |
| MATLAB and Simscape plant models | 6 | 238 | 13 | 0 | 251 |
| Workload calibration and study inputs | 9 | 1,134 | 60 | 109 | 1,303 |
| Normal dispatch and coordinated control | 52 | 6,067 | 375 | 468 | 6,910 |
| Contingencies and service restoration | 33 | 3,715 | 168 | 293 | 4,176 |
| Flexibility regions and certification | 34 | 4,697 | 237 | 460 | 5,394 |
| Uncertainty and out-of-sample tests | 23 | 2,557 | 94 | 250 | 2,901 |
| Model validation and result tables | 46 | 3,872 | 197 | 293 | 4,362 |
| Reproduction and repository utilities | 4 | 395 | 8 | 31 | 434 |

## By language

| Language | Files | Source lines | Comment / doc lines | Blank lines | Physical lines |
|---|---:|---:|---:|---:|---:|
| Python | 238 | 27,799 | 1,380 | 2,541 | 31,720 |
| Simscape language | 2 | 81 | 2 | 0 | 83 |
| MATLAB | 4 | 157 | 11 | 0 | 168 |

## Counting method

The inventory covers the first-party Python, MATLAB and Simscape language files in this release. A source line is a physical line containing code or a declaration. A continued statement can span several lines. A line with code and an inline comment counts once as source. Python docstrings and comment-only lines appear in the comment / doc column. Whitespace-only lines count as blank, including inside docstrings. The three columns add to the physical line count.

The 3 binary Simulink assets comprise two plants and one component library. Their block diagrams are counted as model files. MATLAB builders and Simscape component definitions appear in the source totals above.

## Generated derivative kernel

| File | Physical lines |
|---|---:|
| port_physics.c | 72,246 |
| port_physics.h | 85 |

CasADi generates the C implementation and header from the Python operating-point equations. These files are reported separately. Source totals exclude raw data, numerical results, PDFs, third-party software and unpacked MATLAB model XML.

Run `python reproduce.py stats` from the repository root to regenerate this page and both CSV inventories.

[Per-file inventory](../metadata/source_files.csv) · [Per-component totals](../metadata/code_statistics.csv)

# Simulation platform

The platform takes task placements, load and storage trajectories, converter commands and an initial state. It evaluates terminal power transfer, internal winding currents, DC bus voltage, temperature, damage and surviving service capacity. The case studies supply schedules and disturbances. Both use the same records and conventions.

| Component | Main entry points | Physical scope |
|---|---|---|
| Electrical | [electrical.py](electrical/electrical.py), [impedance_kernel.py](electrical/impedance_kernel.py), [independent_event_replay.py](electrical/independent_event_replay.py) | Four-port bridge power transfer, winding currents, operating-point impedance and event-level switching replay. |
| Electrothermal | [thermal.py](electrothermal/thermal.py), [thermal_cycles.py](electrothermal/thermal_cycles.py), [package_mesh.py](electrothermal/package_mesh.py) | Semiconductor loss, temperature recursion, thermal cycling and spatial thermal validation. |
| Feeder and computing resources | [network.py](network_and_compute/network.py), [multiphase_powerflow.py](network_and_compute/multiphase_powerflow.py), [checkpoints.py](network_and_compute/checkpoints.py) | Feeder voltages, power-flow replay, computing capacity, checkpoint transfer and link limits. |
| Replay | [prepare_replay.py](replay/prepare_replay.py), [dense_bench.py](replay/dense_bench.py) | Reference operating states, command traces, waveform alignment and bench measurements. |
| Simscape | [Switched plant](simscape/SST_FourPort_Switched.slx), [closed-loop plant](simscape/SST_AI_ClosedLoop.slx), [component library](simscape/casebridge_lib.slx) | Physical reference plants with explicit bridge switching and sampled feedback. |
| Derivative kernel | [generator](electrical/build_derivatives.py), [generated C](generated/port_physics.c) | CasADi translation of the operating-point map and its first and second derivatives. |

## MATLAB and Simscape

Use MATLAB R2025a with Simulink, Simscape and the libraries used by the plant, including the Foundation Electrical library. The closed-loop builder also uses the Stateflow API for its MATLAB Function blocks. Make `matlab` available on the command path. These commands run from the repository root.

```sh
python reproduce.py simscape check
python reproduce.py simscape switched
python reproduce.py prepare --supplement /path/to/supplementary-calculation-records.zip
python reproduce.py simscape all
```

The load check opens both plants and the component library. The switched replay builds the physical network and exports winding currents at integration steps of 25, 50 and 100 ns. The full command also runs closed-loop replays, dense trajectories and the metered carrier cases. Model files are copied to `build/run/simscape/` before execution. Simulation records are written to `build/run/results/`.

The component definitions are [FourWinding.ssc](simscape/+casebridge/FourWinding.ssc) and [DynamicCell.ssc](simscape/+casebridge/DynamicCell.ssc). The MATLAB source next to the model files specifies circuit connections, command inputs, integration intervals and output selection.

## Platform and experiment interface

The typical-day dispatch spans 288 five-minute intervals. Schedules identify the method, committed jobs, port, start slot and assigned server capacity. Storage and converter commands accompany each schedule. Fast electrical replay has its own sample times, which are retained in the waveform records. Port A, B and C denote compute-side interfaces throughout. The primary winding is reported separately where applicable.

For numerical work on certified domains, `python reproduce.py module build_derivatives` generates the platform-specific shared library under `build/derivatives/`. This optional step requires a C compiler and CasADi. The archived C source and header are available for inspection alongside the Python equations.


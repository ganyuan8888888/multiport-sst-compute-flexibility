"""One half-bridge high/low-side thermal crosstalk and spatial mesh verification."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from conjugate_thermal import ColdPlateModule, transfer_impedance
from inputs import OUT


def study():
    times = np.unique(np.r_[np.geomspace(1e-4, .15, 18), np.geomspace(.17, 240., 22)])
    report = []
    archives = {}
    for density in (1, 2):
        m = ColdPlateModule(density)
        z, steady = transfer_impedance(m, m.initial(), times, 36., 38.)
        for t, zself, cross, peak, closure in z:
            report.append(dict(mesh=density, cells=m.dimension, time_s=t,
                               self_K_W=zself, mutual_K_W=cross, local_peak_C=peak, closure_J=closure))
        archives[f"x_{density}"] = m.mesh.x
        archives[f"y_{density}"] = m.mesh.y
        archives[f"sheet_{density}"] = m.mesh.sheet(steady.solid, 6)
    pd.DataFrame(report).to_csv(OUT / "package_crosstalk.csv", index=False)
    mesh_mission()
    np.savez_compressed(OUT / "package_temperature_fields.npz", **archives)
    return pd.DataFrame(report).groupby("mesh").last()


def mesh_mission(policy="M4",output="package_M4_mission.csv"):
    d = np.load(OUT / f"device_mission_{policy}.npz")
    losses = d["Pchip"][:, 0, :2]  # Primary bridge, first leg's two switch positions.
    m = ColdPlateModule(1)
    ledger = []
    state = m.initial()
    for slot, p in enumerate(losses):
        state, audit = m.advance(state, p, 300., 38.)
        peaks = m.mesh.junction_peak(state.solid)
        means = m.mesh.junction_average(state.solid)
        ledger.append(dict(slot=slot, high_W=p[0], low_W=p[1], high_mean_C=means[:2].mean(),
                           low_mean_C=means[2:].mean(), max_die_C=peaks.max(),
                           max_outlet_C=state.water[:, -1].max(), pump_W=audit.pump_power_W,
                           source_J=audit.source_J, mass_storage_J=audit.solid_J+audit.liquid_J,
                           heat_export_J=audit.outlet_J, closure_J=audit.closure_J,
                           nonlinear_steps=audit.iterations))
    pd.DataFrame(ledger).to_csv(OUT / output,index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        print(study().to_string())

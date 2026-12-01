"""Recompute all nine R1 quantities from paired observations at the original operating points."""
import json
from zipfile import ZipFile
import numpy as np
import pandas as pd
from electrical import FS, VDC
from inputs import DATA, OUT
from held_workload_mapping import load_session
from validation_pairs import winding_rms_pairs

LIMIT_PERCENT = 7.
LABELS = ("H100 eight-GPU node power", "B200 eight-GPU node power", "Four-port transferred power", "Cycle RMS winding current",
          "Dynamic port voltage", "Port response magnitude", "Port response phase", "Device switching loss", "Peak junction temperature")
GROUPS = ((0,), (1,), (2,), (3,), (4,), (5, 6), (7,), (8,))
UNITS = ("kW", "kW", "W", "A", "V", "mV/kW", "°", "W", "°C")
REFERENCES = ("Public H100 measurements", "Public B200 measurements", "Four-port prototype measurements", "25 ns switching replay",
              "Independent Simscape simulation", "Independent frequency injection", "Datasheet switching energy curves", "Fine-mesh electrothermal simulation")
FIELDS = ("MAE", "RMSE", "max_abs", "relative_percent")


def paired_metrics(pred, ref, origin=0., phase=False):
    pred, ref = np.asarray(pred, dtype=float), np.asarray(ref, dtype=float)
    if pred.shape != ref.shape or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("Incomplete model/reference pairs")
    e = pred - ref
    if phase:
        e = (e+180.) % 360. - 180.
    norm = np.linalg.norm(ref-origin)
    if not norm > 0:
        raise ValueError("Zero reference norm")
    return dict(samples=ref.size, reference_rms=float(norm/np.sqrt(ref.size)),
                MAE=float(abs(e).mean()), RMSE=float(np.sqrt(np.mean(e**2))),
                max_abs=float(np.amax(abs(e))), relative_percent=float(100*np.linalg.norm(e)/norm))


def run():
    results = []
    def add(i, pred, truth, source, *, origin=0., phase=False, before=None):
        metrics = paired_metrics(pred, truth, origin, phase)
        results.append(dict(label=LABELS[i], units=UNITS[i], origin=origin, **metrics,
                            previous_relative_percent=before if before is not None else metrics["relative_percent"],
                            limit_percent=LIMIT_PERCENT, passed=metrics["relative_percent"] <= LIMIT_PERCENT,
                            pair_source=source))

    old_dir = OUT / "r1_before_recalibration"
    old_power = pd.read_csv(old_dir / "workload_map_test_metrics.csv").set_index("hardware")
    new_power = pd.read_csv(OUT / "r1_workload_test_metrics.csv").set_index("hardware")
    selection = json.loads((OUT/"r1_workload_selection.json").read_text(encoding="utf8"))
    if selection != {hw: json.loads(value) for hw, value in new_power.model.items()}:
        raise ValueError("Issued holdout pairs and development selection differ")
    manifest = pd.read_csv(OUT/"sessions.csv")
    tested = manifest.loc[manifest.split.eq("test")]
    if manifest.archive_crc32.duplicated().any() or len(tested) != 8:
        raise ValueError("Changed session split")
    with np.load(OUT / "r1_workload_test_pairs.npz") as pair, ZipFile(DATA/"training.zip") as archive:
        if set(pair.files) != set(tested.archive_crc32.astype(str)):
            raise ValueError("Mismatched held-out sessions")
        files = {entry.CRC: entry for entry in archive.infolist() if entry.filename.endswith(".csv")}
        for row in tested.itertuples():
            # Read the reference with the previous edition's independent loader.
            grid, _, measured, _ = load_session(archive, files[row.archive_crc32], row.task)
            stored = pair[str(row.archive_crc32)]
            np.testing.assert_array_equal(stored[:,0], grid)
            np.testing.assert_array_equal(stored[:,1], measured)
        for i, hw in enumerate(("H100", "B200")):
            group = tested.loc[tested.hardware.eq(hw)]
            packed = np.vstack([pair[str(k)] for k in group.archive_crc32])
            add(i, packed[:,2], packed[:,1], "r1_workload_test_pairs.npz",
                before=old_power.at[hw, "relative_percent"])
            if len(packed) != int(old_power.at[hw,"samples"]):
                raise ValueError("Changed reference sample count")
            np.testing.assert_allclose([results[-1][m] for m in FIELDS], new_power.loc[hw,[
                "MAE_kW","RMSE_kW","max_abs_kW","relative_percent"]].to_numpy(dtype=float),
                rtol=2e-12, atol=1e-12)

    bench = pd.read_csv(OUT / "bench_terminal.csv")
    if len(bench) != 16 or bench.duplicated(["case", "terminal"]).any():
        raise ValueError("Incomplete port-power measurement")
    add(2, bench.calculated_W, bench.measured_W, "bench_terminal.csv")
    estimate, observed = winding_rms_pairs()
    add(3, estimate, observed, "simscape_025ns.csv")

    with np.load(OUT / "r1_voltage_carrier_pairs.npz") as pairs:
        values = np.vstack([pairs[f"case{i}"] for i in (1, 2)])
    if values.shape != (480, 16):
        raise ValueError("Incomplete three-port carrier set")
    old_voltage = paired_metrics(values[:,7:10], values[:,1:4], origin=VDC)
    add(4, values[:,4:7], values[:,1:4], "r1_voltage_carrier_pairs.npz", origin=VDC,
        before=old_voltage["relative_percent"])
    fr = pd.read_csv(OUT / "issued_multisine_channels.csv")
    add(5, fr.predicted_mV_kW, fr.identified_mV_kW, "issued_multisine_channels.csv")
    add(6, fr.model_phase_deg, fr.identified_phase_deg, "issued_multisine_channels.csv", phase=True)
    with np.load(OUT / "device_curves.npz") as curves:
        estimate = np.concatenate([curves[f"Eon_{v}_J"]+curves[f"Eoff_{v}_J"] for v in (600, 800)]) * FS
        truth = np.concatenate([curves[f"Etotal_{v}_J"] for v in (600, 800)]) * FS
    add(7, estimate, truth, "device_curves.npz")
    junction = pd.read_csv(OUT / "issued_paired_mesh_mission.csv")
    add(8, junction.coarse_die_C, junction.fine_die_C, "issued_paired_mesh_mission.csv", origin=38.)

    baseline = json.loads((old_dir/"table.json").read_text(encoding="utf8"))
    for original, indices in zip(baseline["rows"], GROUPS):
        old_display = [float(n) for n in original[-1].split(" / ")]
        np.testing.assert_allclose(old_display, [results[j]["previous_relative_percent"] for j in indices],
                                   rtol=0, atol=5.01e-5 if len(indices)==1 else 5.01e-7)
    scores = pd.DataFrame(results)
    scores.to_csv(OUT / "r1_validation_metrics.csv", index=False, encoding="utf-8-sig")
    print(scores[["label","samples","previous_relative_percent","relative_percent","passed"]].to_string(index=False))


if __name__ == "__main__":
    run()

"""Hardware-specific telemetry power maps. Select on development sessions, score untouched sessions once."""
from zipfile import ZipFile
import argparse
import json
import re
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from held_workload_mapping import spectral
from inputs import DATA, OUT


def smooth(signal, tau, dt):
    keep = np.exp(-dt / tau)
    return lfilter([1.0 - keep], [1.0, -keep], signal, zi=[keep * signal[0]])[0]


def session(archive, entry, task):
    # There is intentionally no Power_TDP telemetry here. It is derived from the wattmeter.
    def required(name):
        return (name in ("timestamp", "cpu_utilization_percent") or
                (name.startswith("gpu") and name.endswith(("_utilization_percent", "_mem_utilization",
                                                           "_mem_used_MB", "_temp_C", "_power_W"))))
    data = pd.read_csv(archive.open(entry), usecols=required)
    stamp = pd.to_datetime(data.timestamp, format="mixed").astype("int64").to_numpy() / 1e9

    def device_array(suffix):
        return data[[f"gpu{j}_{suffix}" for j in range(8)]].to_numpy(dtype=float)
    u = device_array("utilization_percent") / 100.
    m = device_array("mem_utilization") / 100.
    ram = device_array("mem_used_MB").mean(1) / 1024.
    temp = device_array("temp_C")
    cpu = data.cpu_utilization_percent.to_numpy() / 100.
    watts = device_array("power_W").sum(1) / 1000.
    raw = np.column_stack([u.mean(1), u.std(1), m.mean(1), m.std(1), ram, cpu, watts])
    valid = np.isfinite(raw).all(1) & np.isfinite(stamp)
    stamp, raw, u, m, temp = [a[valid] for a in (stamp, raw, u, m, temp)]
    unique = np.r_[True, np.diff(stamp) > 0]
    stamp, raw, u, m, temp = [a[unique] for a in (stamp, raw, u, m, temp)]
    stamp -= stamp[0]
    dt = np.median(np.diff(stamp))
    grid = np.arange(0., stamp[-1], dt)
    # Score the same interpolated wattmeter samples as the issued table. Independent
    # predictors are available at or before the prediction instant (zero-order hold).
    last = np.searchsorted(stamp, grid, side="right") - 1
    y = np.interp(grid, stamp, raw[:, 6])
    util, spread, mem, mem_spread, _, host = raw[last, :6].T
    llm = float(task == "LLM")
    fields = [util, spread, mem, mem_spread, host, np.full_like(grid, llm),
              np.mean(u * m, axis=1)[last], (u > .90).mean(1)[last],
              (u < .05).mean(1)[last], np.maximum(util - mem, 0.),
              np.divide(mem, .1 + util)]
    for signal in (util, mem, spread, host):
        fields.extend(smooth(signal, tau, dt) for tau in (.10, .40, 1.2, 4.))
    for signal in (util, mem):
        for tau in (.12, .5, 1.):
            count = int(round(tau / dt))
            fields.append(signal - signal[np.maximum(0, np.arange(len(grid)) - count)])
    widths = {"activity": len(fields)}
    name = entry.filename.rsplit("/", 1)[-1]
    def size(pattern):
        return float(re.search(pattern, name).group(1))
    batch = size(r"BatchSize(\d+)")
    if task == "LLM":
        model = size(r"Lamma(\d+)B") / 8.
        sequence = size(r"SeqLength(\d+)") / 2048.
        batch /= 16.
    else:
        model = size(r"ModelSize(\d+)") / 128.
        sequence = (size(r"ImageSize(\d+)") / 32.) ** 2
        batch /= 128.
    # Saturating descriptors allow interpolation between batch sizes before execution.
    # The interaction vanishes on idle devices, irrespective of the admitted job.
    for ratio in (model, batch, sequence, batch * sequence):
        scaled = ratio / (1. + ratio) - .5
        fields.extend((scaled * util, scaled * mem))
    widths["task_profile"] = len(fields)
    # A lagged independent temperature probe gives a thermal state, especially when
    # all eight devices report full SM occupancy at different arithmetic intensities.
    # Invalid zero temperature codes use only past readings and other available probes.
    temp[(temp < 5.) | (temp > 110.)] = np.nan
    temp = pd.DataFrame(temp).ffill().to_numpy()
    median = np.nanmedian(temp, axis=1)
    if not np.isfinite(median).all():
        raise ValueError("Missing all initial temperature channels")
    temp = np.where(np.isfinite(temp), temp, median[:, None])
    probe = temp[np.maximum(0, last - 1)]
    center = probe.mean(1)
    # Common inlet-temperature offsets cancel in temporal differences. Also track
    # a slowly warming, quickly cooling lower envelope using only prior probes.
    floor = np.empty_like(center)
    floor[0] = center[0]
    drift = -np.expm1(-dt / 90.)
    for j in range(1, len(center)):
        floor[j] = min(center[j], floor[j-1] + drift*(center[j]-floor[j-1]))
    fields.append(center-floor)
    for tau in (.12, .4, 1.2, 4., 15., 60.):
        fields.append(center - smooth(center, tau, dt))
    widths["thermal_transient"] = len(fields)
    fields.extend((center, np.std(probe, axis=1)))
    widths["activity_thermal"] = len(fields)
    return grid, np.asarray(fields, dtype="float32").T, y, dt, widths


class PowerMap:
    def __init__(self, width, leaves):
        self.width = width
        self.linear = Ridge(alpha=60., solver="lsqr", tol=1.e-6)
        self.scaler = StandardScaler()
        self.nonlinear = HistGradientBoostingRegressor(max_leaf_nodes=leaves, max_iter=150,
                         min_samples_leaf=64, l2_regularization=2., random_state=1325,
                         early_stopping=False)

    def fit(self, x, y):
        inputs = x[:, :self.width]
        scaled = self.scaler.fit_transform(inputs).astype(float)
        self.linear.fit(scaled, y)
        self.nonlinear.fit(inputs, y - self.linear.predict(scaled))
        return self

    def predict(self, x):
        inputs = x[:, :self.width]
        return self.linear.predict(self.scaler.transform(inputs).astype(float)) + self.nonlinear.predict(inputs)


def errors(y, pred):
    err = pred - y
    return dict(MAE_kW=float(np.mean(abs(err))), RMSE_kW=float(np.sqrt(np.mean(err**2))),
                max_abs_kW=float(np.max(abs(err))), relative_percent=float(100*np.linalg.norm(err)/np.linalg.norm(y)))


def run(development_only=False):
    meta = pd.read_csv(OUT / "sessions.csv")
    if meta.archive_crc32.duplicated().any():
        raise ValueError("Session overlap across splits")
    selected, trials, summary, held_rows, traces = {}, [], [], [], {}
    candidates = [(family, leaves) for family in ("activity", "task_profile", "thermal_transient", "activity_thermal")
                  for leaves in (9, 25)]
    with ZipFile(DATA / "training.zip") as archive, threadpool_limits(1):
        files = {entry.CRC:entry for entry in archive.infolist() if entry.filename.endswith(".csv")}
        for hw, group in meta.groupby("hardware"):
            def load(row):
                return session(archive, files[row.archive_crc32], row.task)
            fit_x, fit_y = [], []
            for row in group[group.split == "fit"].itertuples():
                _, x, y, _, base = load(row)
                ix = np.linspace(0, len(y) - 1, min(6500, len(y)), dtype=int)
                fit_x.append(x[ix])
                fit_y.append(y[ix])
            train_x = np.concatenate(fit_x)
            train_y = np.concatenate(fit_y)
            dev = [(row, *load(row)[1:3]) for row in group[group.split == "validation"].itertuples()]
            models, scores = {}, {}
            for family, leaves in candidates:
                key = f"{family}-{leaves}"
                width = base[family]
                model = PowerMap(width, leaves).fit(train_x, train_y)
                scores[key] = {task: [] for task in group.task.unique()}
                for row, x, y in dev:
                    metric = errors(y, model.predict(x))
                    scores[key][row.task].append(metric["relative_percent"]**2)
                    trials.append(dict(hardware=hw, candidate=key, task=row.task, archive_crc32=row.archive_crc32, **metric))
                models[key] = model
            # The job class is part of the command. H100 compute-heavy LLM kernels
            # and intermittent diffusion kernels can need different state information.
            selected[hw] = {task: min(scores, key=lambda key: np.mean(scores[key][task]))
                            for task in group.task.unique()}
            print(hw, "development selections", selected[hw], flush=True)
            if development_only:
                continue
            targets, predictions = [], []
            for row in group[group.split == "test"].itertuples():
                grid, x, y, dt, _ = load(row)
                pred = models[selected[hw][row.task]].predict(x)
                f, fp, band, pb = spectral(y, pred, dt)
                measurement = errors(y, pred)
                held_rows.append(dict(hardware=hw, task=row.task, archive_crc32=row.archive_crc32, n=len(y),
                    dt=dt, **measurement, mean_bias_kW=float(np.mean(pred-y)), peak_error_kW=pred.max()-y.max(),
                    ripple_sd_error_kW=pred.std()-y.std(), measured_peak_Hz=f, predicted_peak_Hz=fp,
                    measured_band_kW2=band, predicted_band_kW2=pb))
                targets.append(y)
                predictions.append(pred)
                # Full time/target/prediction for independent rescoring and native sampling.
                traces[str(row.archive_crc32)] = np.column_stack([grid, y, pred])
            ref = np.concatenate(targets)
            summary.append(dict(hardware=hw, samples=len(ref), **errors(ref, np.concatenate(predictions)),
                                model=json.dumps(selected[hw], sort_keys=True)))
    if development_only:
        print(pd.DataFrame(trials).to_string(index=False), flush=True)
        return
    pd.DataFrame(trials).to_csv(OUT/"r1_workload_development.csv", index=False)
    (OUT/"r1_workload_selection.json").write_text(json.dumps(selected, indent=2), encoding="utf8")
    np.savez_compressed(OUT/"r1_workload_test_pairs.npz", **traces)
    pd.DataFrame(held_rows).to_csv(OUT/"r1_workload_test_sessions.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT/"r1_workload_test_metrics.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--development", action="store_true")
    run(ap.parse_args().development)

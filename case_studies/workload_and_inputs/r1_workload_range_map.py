"""Use a telemetry-only thermal map for LLM job sizes beyond the measured calibration envelope."""
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from held_workload_mapping import spectral
from inputs import DATA, OUT
from r1_workload_calibration import errors, session, PowerMap


def run():
    manifest = pd.read_csv(OUT/"sessions.csv")
    manifest["batch"] = manifest.file.str.extract(r"BatchSize(\d+)", expand=False).astype(int)
    manifest["billions"] = pd.to_numeric(manifest.file.str.extract(r"Lamma(\d+)B", expand=False))
    trials = pd.read_csv(OUT/"r1_workload_transfer_development.csv")
    baseline = pd.read_csv(OUT/"r1_workload_test_sessions.csv").set_index("archive_crc32")
    selection = json.loads((OUT/"r1_workload_selection.json").read_text(encoding="utf8"))
    summaries, issued, decisions = [], {}, []
    source = OUT/"r1_workload_test_pairs.npz"
    with ZipFile(DATA/"training.zip") as archive, np.load(source) as first, threadpool_limits(1):
        files = {e.CRC:e for e in archive.infolist() if e.filename.endswith(".csv")}
        for hw, group in manifest.groupby("hardware"):
            fit = group.loc[group.split.eq("fit")]
            llm = fit.loc[fit.task.eq("LLM"), ["batch","billions"]]
            lo, hi = llm.min(), llm.max()
            # Gate the extrapolation rule using only held-size development folds.
            blocked = trials.loc[trials.hardware.eq(hw) & trials.fold.isin(["hold larger batch","hold smaller model"])]
            if set(blocked.fold) != {"hold larger batch", "hold smaller model"}:
                raise ValueError("Missing held-configuration development test")
            scores = blocked.pivot(index="archive_crc32", columns="model",values="relative_percent")
            enabled = bool((scores["activity and thermal without job size"] < scores["task and thermal"]).all())
            current = dict(selection[hw])
            current["outside_llm_range"] = "activity and lagged temperature" if enabled else "ordinary map"
            current["fitted_LLM_batch"] = [int(lo.batch),int(hi.batch)]
            current["fitted_LLM_model_B"] = [float(lo.billions),float(hi.billions)]
            selection[hw] = current
            xs, ys = [], []
            for row in fit.itertuples():
                _, x, y, _, widths = session(archive,files[row.archive_crc32],row.task)
                columns = np.r_[0:widths["activity"],widths["task_profile"]:widths["activity_thermal"]]
                take = np.linspace(0,len(y)-1,min(len(y),6500),dtype=int)
                xs.append(x[take][:,columns])
                ys.append(y[take])
            transfer = PowerMap(len(columns),25).fit(np.vstack(xs),np.concatenate(ys))
            targets, estimates = [], []
            for row in group.loc[group.split.eq("test")].itertuples():
                key = str(row.archive_crc32)
                previous = first[key]
                t, y, pred = previous.T
                outside = row.task == "LLM" and (row.batch < lo.batch or row.batch > hi.batch or
                                                   row.billions < lo.billions or row.billions > hi.billions)
                used = enabled and outside
                if used:
                    grid, x, meter, dt, _ = session(archive, files[row.archive_crc32], row.task)
                    np.testing.assert_array_equal(t, grid)
                    np.testing.assert_array_equal(y, meter)
                    pred = transfer.predict(x[:,columns])
                    f, fp, band, pb = spectral(y,pred,dt)
                    values = errors(y,pred)
                    for col,val in dict(**values,mean_bias_kW=(pred-y).mean(),peak_error_kW=pred.max()-y.max(),
                                        ripple_sd_error_kW=pred.std()-y.std(), measured_peak_Hz=f,
                                        predicted_peak_Hz=fp,measured_band_kW2=band,predicted_band_kW2=pb).items():
                        baseline.loc[row.archive_crc32,col] = val
                issued[key] = np.column_stack([t,y,pred])
                scores_new = errors(y,pred)
                decisions.append(dict(hardware=hw,task=row.task,archive_crc32=row.archive_crc32,batch=row.batch,
                                      outside_llm_range=outside,transfer_used=used,prior_percent=errors(y, previous[:,2])["relative_percent"],
                                      new_percent=scores_new["relative_percent"]))
                targets.append(y)
                estimates.append(pred)
            y = np.concatenate(targets)
            summaries.append(dict(hardware=hw,samples=len(y),**errors(y,np.concatenate(estimates)),
                                  model=json.dumps(current,sort_keys=True)))
    np.savez_compressed(OUT/"r1_range_test_pairs.npz",**issued)
    baseline.reset_index().to_csv(OUT/"r1_range_test_sessions.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUT/"r1_range_test_metrics.csv",index=False)
    pd.DataFrame(decisions).to_csv(OUT/"r1_range_decisions.csv",index=False)
    (OUT/"r1_range_selection.json").write_text(json.dumps(selection,indent=2),encoding="utf8")
    print(pd.DataFrame(decisions).to_string(index=False), flush=True)
    print(pd.DataFrame(summaries)[["hardware","samples","RMSE_kW","relative_percent"]].to_string(index=False))


if __name__ == "__main__":
    run()

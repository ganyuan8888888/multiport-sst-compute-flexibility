"""Development-only extrapolation checks for the LLM records outside the fitted batch range."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT, DATA
from r1_workload_calibration import session, PowerMap, errors


def run():
    manifest = pd.read_csv(OUT/"sessions.csv")
    dev = manifest.loc[manifest.split.isin(["fit","validation"])].copy()
    dev["batch"] = dev.file.str.extract(r"BatchSize(\d+)", expand=False).astype(int)
    rows = []
    with ZipFile(DATA/"training.zip") as archive, threadpool_limits(1):
        files = {e.CRC:e for e in archive.infolist() if e.filename.endswith(".csv")}
        for hw, group in dev.groupby("hardware"):
            traces = {}
            for record in group.itertuples():
                _, x, y, _, widths = session(archive, files[record.archive_crc32], record.task)
                # Fixed subsample for refits. Scores use the whole target session.
                needs_full_record = (record.task == "LLM" and
                                     (record.split == "validation" or record.batch == group.loc[group.task.eq("LLM"), "batch"].max()
                                      or "Lamma1B_" in record.file))
                if not needs_full_record:
                    take = np.linspace(0,len(y)-1,min(len(y),6500),dtype=int)
                    x, y = x[take], y[take]
                traces[record.archive_crc32] = (x, y)
            fit = group.loc[group.split.eq("fit")]
            language = fit.task.eq("LLM")
            folds = [
                ("hold larger batch", fit.index[language & fit.batch.eq(fit.loc[language,"batch"].max())]),
                ("hold smaller model", fit.index[language & fit.file.str.contains("Lamma1B_")]),
                ("original validation", group.index[group.split.eq("validation") & group.task.eq("LLM")])]
            for name, unseen in folds:
                devices = fit.drop(index=unseen, errors="ignore")
                xtrain, ytrain = [], []
                for record in devices.itertuples():
                    x, y = traces[record.archive_crc32]
                    take = np.linspace(0,len(y)-1,min(len(y),6500),dtype=int)
                    xtrain.append(x[take])
                    ytrain.append(y[take])
                xx, yy = np.vstack(xtrain), np.concatenate(ytrain)
                columns = {"task and thermal": np.arange(widths["activity_thermal"]),
                           "activity and thermal without job size": np.r_[0:widths["activity"],
                                                                        widths["task_profile"]:widths["activity_thermal"]]}
                for kind, ix in columns.items():
                    model = PowerMap(len(ix), 25).fit(xx[:,ix], yy)
                    for record in group.loc[unseen].itertuples():
                        x,y = traces[record.archive_crc32]
                        score = errors(y, model.predict(x[:,ix]))
                        rows.append(dict(hardware=hw, fold=name, model=kind, archive_crc32=record.archive_crc32,
                                         batch=record.batch, samples=len(y), **score))
                print(hw,name,flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"r1_workload_transfer_development.csv", index=False)
    print(df.groupby(["hardware","model"]).relative_percent.agg(["mean","max"]).to_string(),flush=True)


if __name__ == "__main__":
    run()

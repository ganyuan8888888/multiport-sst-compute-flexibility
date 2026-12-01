"""Verify upstream data and install numerical supplements against the release inventories."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import urllib.request
from zipfile import ZipFile

from study_paths import DATA, REPOSITORY

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()

def inventory(name):
    with (REPOSITORY / "metadata" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def verified(path, row):
    return path.is_file() and path.stat().st_size == int(row["bytes"]) and sha256(path) == row["sha256"]

def atomic_install(stream, dest, row):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            shutil.copyfileobj(stream, f, 1024 * 1024)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if not verified(tmp, row):
            raise ValueError(f"Size or SHA-256 differs from the registered source for {dest.name}.")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)

def upstream(group, archive=None):
    all_rows = json.loads((REPOSITORY / "metadata/upstream_sources.json").read_text("utf-8"))
    names = {"case33bw.m", *(f"com_{i}.parquet" for i in (1040, 1056, 1101, 1102))}
    rows = [r for r in all_rows if group == "all" or r["name"] in names]
    if archive:
        install_archive(archive, rows, DATA, field="name")
    else:
        for row in rows:
            dest = DATA / row["name"]
            if verified(dest, row):
                continue
            req = urllib.request.Request(row["url"], headers={"User-Agent": "Multiport-SST-Research-Data/1.0"})
            with urllib.request.urlopen(req, timeout=90) as response:
                atomic_install(response, dest, row)
    print(f"Verified {len(rows)} upstream files in {DATA}.")

def install_archive(path, rows, root, field="path"):
    with ZipFile(path) as archive:
        index = archive.namelist()
        if len(index) != len(set(index)):
            raise ValueError("Duplicate archive member.")
        for row in rows:
            name = row[field]
            dest = root / name
            if not dest.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Invalid manifest path {name!r}")
            if verified(dest, row):
                continue
            info = archive.getinfo(name)
            if info.file_size != int(row["bytes"]) or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Unexpected archive member {name!r}")
            with archive.open(info) as stream:
                atomic_install(stream, dest, row)

def verify_reference():
    rows = inventory("record_index.csv")
    for row in rows:
        if not verified(REPOSITORY / "results" / row["path"], row):
            raise ValueError("Reference record mismatch: " + row["path"])
    available = {row["path"] for row in rows}
    table_sources = json.loads((REPOSITORY / "metadata/table_sources.json").read_text("utf-8"))
    if set(table_sources) != {f"R{n}" for n in range(1, 8)}:
        raise ValueError("Incomplete table source index.")
    for table, patterns in table_sources.items():
        for pattern in patterns:
            files = list((REPOSITORY / "results").glob(pattern))
            if not files or any(p.relative_to(REPOSITORY / "results").as_posix() not in available for p in files):
                raise ValueError(f"Unregistered input for {table}: {pattern}")
    tables = inventory("table_files.csv")
    if {row["path"] for row in tables} != {f"publication/tables/R{i}.csv" for i in range(1, 8)}:
        raise ValueError("The table manifest does not identify the seven reference CSVs.")
    for row in tables:
        if not verified(REPOSITORY / row["path"], row):
            raise ValueError("Table checksum mismatch: " + row["path"])
    observations = inventory("observation_index.csv")
    ids = [f"R{i:02d}{suffix}" for i in range(1, 21) for suffix in "abcd"]
    if [r["observation"] for r in observations] != ids:
        raise ValueError("The observation index is incomplete or out of order.")
    sources = {"results/" + r["path"]: r["sha256"] for r in rows}
    upstream_files = json.loads((REPOSITORY / "metadata/upstream_sources.json").read_text("utf-8"))
    sources.update({"data/" + r["name"]: r["sha256"] for r in upstream_files})
    for record in observations:
        trace = json.loads((REPOSITORY / record["input_manifest"]).read_text("utf-8"))
        if trace["id"] != record["observation"] or not trace["inputs"]:
            raise ValueError("Incomplete observation: " + record["observation"])
        for name, expected in trace["inputs"].items():
            if sources.get(name) != expected:
                raise ValueError(f"Numerical input mismatch for {trace['id']}: {name}")
    return len(rows), len(observations), len(tables)

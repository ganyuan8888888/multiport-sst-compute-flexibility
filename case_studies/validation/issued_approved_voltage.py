"""Repeat the two manuscript experiments using their original Simscape gate implementation."""
import shutil
import subprocess
from threadpoolctl import threadpool_limits
from inputs import ROOT
from prepare_replay import prepare
from independent_event_replay import mean_waveforms
from carrier_edge_validation import run as carrier_comparison
from requalified_normal import CASES


def run(policy=None, prefix="issued_panel_"):
    matlab=shutil.which("matlab")
    if not matlab:
        raise FileNotFoundError("MATLAB + Simscape Electrical required for the original closed-loop replay")
    prepare(policy or CASES["M4"],prefix,(1,2))
    subprocess.run([matlab,"-singleCompThread","-noFigureWindows","-batch",
                    f"addpath('program');build_closed_replay('{prefix}',1:2)"],cwd=ROOT,check=True)
    mean_waveforms(prefix)
    carrier_comparison(prefix)


if __name__=="__main__":
    with threadpool_limits(1):
        run()

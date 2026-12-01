"""Recompute published P–Q slices using the latest task placements and bank trajectories."""
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from inputs import ROOT
from study_paths import module_path

def stage(script):
    env=dict(os.environ,SST_ISSUED_PQ="1")
    subprocess.run([sys.executable,str(module_path(script))],env=env,cwd=ROOT,check=True)

def run():
    with ThreadPoolExecutor(2) as pool:
        edge=pool.submit(stage,"pq_edge_refinement")
        tangent=pool.submit(stage,"pq_history_tangent")
        stage("pq_service_sections")
        edge.result();tangent.result()
        plane=pool.submit(stage,"pq_polygon_sections")
        stage("pq_daily_fibres")
        plane.result()
        display=pool.submit(stage,"pq_drawing_facets")
        stage("pq_dispatch_missions")
        display.result()
        stage("certified_daily_sections")

if __name__=="__main__":run()

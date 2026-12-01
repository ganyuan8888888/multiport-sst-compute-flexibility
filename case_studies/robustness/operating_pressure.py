"""Nonlinear demand-multiplier sensitivity retaining the shared heat-sink history."""
from dataclasses import replace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from electrical import electrical_input, BusModel
from thermal import mission
from inputs import OUT


def study():
    day=np.load(OUT/"day_M4.npz")
    multiplier=np.linspace(.72,1.8,31)
    traces=[]
    for factor in multiplier:
        net=day["load"]*factor-day["battery"]
        rms=[]
        for p in net:
            ph,i,loss=electrical_input(p*1000.)
            rms.append(i)
        tj,chip,index,plate,cycles=mission(rms,ambient=38.)
        traces.append(np.c_[tj,np.max(rms,axis=1),plate])
    np.savez_compressed(OUT/"thermal_load_stress.npz",multiplier=multiplier,time=np.arange(288)/12.,
                        trace=np.array(traces),labels=["T_primary","T_A","T_B","T_C","rms_max","plate_rise"])


if __name__=="__main__":
    with threadpool_limits(1):
        study()

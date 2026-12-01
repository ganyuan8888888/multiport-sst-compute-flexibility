"""Carrier-edge integration and current-telemetry energy balance against archived Simscape voltages."""
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from threadpoolctl import threadpool_limits
from switching_voltage_reference import njit, derivative
from electrical import FS,VDC,CELLS,L,C,R_WIND,KP,KI,TAUL,TAUS
from inputs import OUT


@njit(cache=True)
def edge_voltage(initial, cap_step, query):
    period=1./FS
    x=np.zeros(13);x[:4]=initial[5:9];x[4:7]=VDC
    x[7:10]=initial[9:12]/(CELLS*VDC);x[10:13]=initial[12:15]/(CELLS*VDC)
    delay=np.full(3,VDC);integ=np.zeros(3);phase=np.zeros(4)
    means=np.zeros((240,3));instant=np.zeros((len(query),3));q=0
    for k in range(240):
        err=VDC-delay;raw=initial[2:5]+KP*err+KI*integ
        phase[1:]=np.minimum(.85,np.maximum(-.85,raw))
        integ+=period*(err+(phase[1:]-raw)/KP);delay=x[4:7].copy()
        load=initial[9:12] if k<70 else initial[15:18]
        batt=initial[12:15] if k<70 else initial[18:21]
        # Edges are recalculated at each PI update. Modulo also handles a negative phase.
        edges=np.zeros(18);edges[-1]=period
        for b in range(4):
            offset=phase[b]/(2*np.pi)*period
            for half in range(2):
                start=offset+.5*half*period
                edges[1+4*b+2*half]=start%period
                edges[2+4*b+2*half]=(start+120e-9)%period
        edges.sort()
        for lo,hi in zip(edges[:-1],edges[1:]):
            if hi-lo<1e-16:continue
            pos=((lo+hi)/(2*period)-phase/(2*np.pi))%1.
            gate=np.where(pos<.5,1.,-1.)
            blank=(pos<120e-9/period)|((pos>=.5)&(pos<.5+120e-9/period))
            n=max(1,int(np.ceil((hi-lo)/cap_step)));h=(hi-lo)/n
            for j in range(n):
                # Freewheeling current selects the diode polarity at each substep.
                for b in range(4):
                    if blank[b]:gate[b]=-np.sign(x[b])
                before=x[4:7].copy()
                k1=derivative(x,gate,load,batt);k2=derivative(x+.5*h*k1,gate,load,batt)
                k3=derivative(x+.5*h*k2,gate,load,batt);k4=derivative(x+h*k3,gate,load,batt)
                x+=h/6*(k1+2*k2+2*k3+k4)
                means[k]+=.5*(before+x[4:7])*(h/period)
                start=k*period+lo+j*h
                while q<len(query) and query[q]<=start+h+2e-15:
                    frac=min(1.,max(0.,(query[q]-start)/h))
                    instant[q]=before+frac*(x[4:7]-before);q+=1
    if q!=len(query):raise ValueError("Missing oscilloscope timestamps")
    return means,instant


@njit(cache=True)
def winding_energy_record(time,winding,initial):
    # Integral of terminal voltage times current for an affine current segment.
    # Terminal flux includes all four windings through the differential-inductance matrix.
    vc=np.full(3,VDC);out=np.empty((len(time),3));out[0]=vc
    il=initial[9:12]/(CELLS*VDC);ib=initial[12:15]/(CELLS*VDC)
    for k in range(1,len(time)):
        h=time[k]-time[k-1];a=winding[k-1];b=winding[k]
        magnetic=.5*(a+b)*(L@(b-a))
        winding_energy=(magnetic+h*R_WIND*(a*a+a*b+b*b)/3.)[1:]
        load=initial[9:12] if .5*(time[k-1]+time[k])<.0035 else initial[15:18]
        batt=initial[12:15] if .5*(time[k-1]+time[k])<.0035 else initial[18:21]
        pred=vc.copy()
        for _ in range(3):
            mid=.5*(vc+pred)
            tl=load/(CELLS*mid);tb=batt/(CELLS*mid)
            loadcharge=tl*h-(il-tl)*TAUL*np.expm1(-h/TAUL)
            batcharge=tb*h-(ib-tb)*TAUS*np.expm1(-h/TAUS)
            rad=vc**2+2*CELLS/C*(mid*(batcharge-loadcharge)-winding_energy)
            pred=np.sqrt(rad)
        il=tl+(il-tl)*np.exp(-h/TAUL);ib=tb+(ib-tb)*np.exp(-h/TAUS)
        vc=pred;out[k]=vc
    return out


def carrier_means(t, wave):
    records=[]
    for i in range(240):
        a=i/FS;b=(i+1)/FS
        x=np.r_[a,t[(t>a+1e-12)&(t<b-1e-12)],b]
        y=np.column_stack([np.interp(x,t,p) for p in wave.T])
        records.append(trapezoid(y,x,axis=0)*FS)
    return np.asarray(records)


def run(prefix=""):
    data={};rows=[];ripple=[]
    archived=np.load(OUT/(prefix+"averaged_independent_windows.npz"))
    digital=np.load(OUT/"clocked_voltage_validation.npz") if not prefix else None
    for case in (1,2):
        key=f"case{case}";initial=np.loadtxt(OUT/f"{prefix}closed_init_{case}.csv",delimiter=",")
        sample=np.loadtxt(OUT/f"{prefix}closed_replay_{case}.csv",delimiter=",")
        t=sample[:,0];v=sample[:,1:4];wind=sample[:,4:8].copy()
        reference=carrier_means(t,v)
        if not np.allclose(reference,archived[key][:,1:4],atol=1e-8,rtol=0):raise ValueError("Carrier mean mismatch")
        coarse,_=edge_voltage(initial,2.e-7,t);fine,raw=edge_voltage(initial,1.e-7,t)
        check,raw2=edge_voltage(initial,5.e-8,t)
        reconstructed=winding_energy_record(t,wind,initial);rmeans=carrier_means(t,reconstructed)
        data[key+"_means"]=np.c_[reference,check,rmeans];data[key+"_wave"]=np.c_[t,raw2,reconstructed]
        # Time-weight the nonuniform oscilloscope record and remove the measured DC
        # separately within each 50 us carrier before comparing actual switching ripple.
        for j in range(240):
            a=j/FS;b=(j+1)/FS
            local=np.r_[a,t[(t>a+1e-12)&(t<b-1e-12)],b]
            for p in range(3):
                yr=np.interp(local,t,v[:,p]);yp=np.interp(local,t,raw2[:,p])
                ym=trapezoid(yr,local)*FS;pm=trapezoid(yp,local)*FS
                yr-=ym;yp-=pm
                ripple.append((case,"ABC"[p],j,len(local),np.ptp(yr),np.ptp(yp),
                               trapezoid(yr*yr,local),trapezoid((yp-yr)**2,local),ym,pm))
        candidates={"Averaged":archived[key][:,4:7],"Edge resolved":check,"Given winding record":rmeans}
        if digital is not None:
            candidates["Digital 100 ns"]=digital[key][:,3:6]
        for name,pred in candidates.items():
            for port in range(3):
                ref=reference[:,port];d=pred[:,port]-ref
                rows.append((case,"ABC"[port],name,len(d),np.mean(abs(d)),np.sqrt(np.mean(d*d)),
                             max(abs(d)),100*np.linalg.norm(d)/np.linalg.norm(ref-VDC),
                             np.max(abs(check[:,port]-fine[:,port])),np.max(abs(fine[:,port]-coarse[:,port]))))
    pd.DataFrame(ripple,columns="case port carrier samples reference_peak_to_peak_V event_peak_to_peak_V reference_ac_V2s ac_error_V2s reference_mean_V event_mean_V".split()).to_csv(OUT/(prefix+"r20_carrier_ripple_pairs.csv"),index=False)
    np.savez_compressed(OUT/(prefix+"carrier_edge_comparison.npz"),**data)
    pd.DataFrame(rows,columns="case port model carriers MAE_V RMSE_V max_abs_V ripple_NRMSE_pct refine_100_50ns_V refine_200_100ns_V".split()).to_csv(OUT/(prefix+"carrier_edge_errors.csv"),index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()

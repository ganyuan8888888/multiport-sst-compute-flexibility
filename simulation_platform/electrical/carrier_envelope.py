"""Half-cycle exact event integration and measured-curve electrothermal propagation."""
import numpy as np
from electrical import B, FS
from stack_emt import njit
from commutation_losses import Curves, deadtime_charge


@njit(cache=True)
def scalar_interp(point, base, delta, size):
    s = min(size - 1., max(0., (point - base) / delta))
    i = min(size - 2, int(s))
    return i, s-i


@njit(cache=True)
def interpolate2(table, t, amp):
    ti, tf = scalar_interp(t, 20., 2., table.shape[0])
    ai, af = scalar_interp(abs(amp), 0., .25, table.shape[1])
    return ((1.-tf)*((1.-af)*table[ti,ai] + af*table[ti,ai+1]) +
            tf*((1.-af)*table[ti+1,ai] + af*table[ti+1,ai+1]))


@njit(cache=True)
def interpolate_edge(table, t, current, voltage):
    ti, ft = scalar_interp(t, 20., 2., table.shape[0])
    ai, fa = scalar_interp(current, -48., .25, table.shape[1])
    vi, fv = scalar_interp(voltage, 760., 2., table.shape[2])
    result = 0.
    for k in range(2):
        wt = ft if k else 1.-ft
        for j in range(2):
            wa = fa if j else 1.-fa
            result += wt*wa*((1.-fv)*table[ti+k,ai+j,vi] + fv*table[ti+k,ai+j,vi+1])
    return result


def loss_tables():
    from inputs import OUT
    tables = OUT / "mission_device_tables.npz"
    if tables.exists():
        with np.load(tables) as d:
            return tuple(d[k].copy() for k in ("rds", "edge", "rf", "tau"))
    curves = Curves()
    amps = np.arange(-48., 48.01, .25)
    temp = np.arange(20., 150.1, 2.)
    volt = np.arange(760., 840.1, 2.)
    r = curves.resistance(np.arange(0., 48.01, .25)[None,:], temp[:,None])
    edge = np.zeros((len(temp), len(amps), len(volt)))
    blank = 120e-9
    for i, v in enumerate(volt):
        clamp = [deadtime_charge(curves, current, True, v, blank) for current in amps]
        residual = np.array([c[0] for c in clamp])
        duration = np.array([c[1] for c in clamp])
        # Half-wave symmetry makes the four transistors in a bipolar bridge
        # equipowered for equal junction temperatures. One on + one off per cycle.
        eon = curves.turn_energy("on", abs(amps)[None,:], temp[:,None], residual[None,:])
        eoff = curves.turn_energy("off", abs(amps)[None,:], temp[:,None], v)
        edi = curves.diode_voltage(amps[None,:], temp[:,None]) * duration[None,:] * abs(amps)
        lost = blank * amps**2 * curves.resistance(amps[None,:], temp[:,None])
        edge[:,:,i] = FS * (eon + eoff + edi - lost)
    d = curves.data
    np.savez_compressed(tables, rds=r, edge=edge, rf=d["foster_K_W"], tau=d["foster_s"])
    return r, edge, d["foster_K_W"], d["foster_s"]


@njit(cache=True)
def sort_events(phase, edges, locations, pos):
    # Each bipolar bridge changes polarity once in [0, 1/2). Equal instants
    # remain together, and their zero-duration intervals contribute no energy.
    for j in range(4):
        lag = phase[j]/(2.*np.pi)
        locations[j] = lag % .5
        associated = lag % 1.
        pos[j] = 1. if associated < .5 else -1.
        edges[j+1] = locations[j]
    edges[0] = 0.
    edges[5] = .5
    for i in range(2,5):
        x = edges[i]
        j = i-1
        while j > 0 and edges[j] > x:
            edges[j+1] = edges[j]
            j -= 1
        edges[j+1] = x


@njit(cache=True)
def magnetic_cycle(phase, v, edges, locations, pos, current, signs, rms, comm):
    sort_events(phase, edges, locations, pos)
    for j in range(4):
        current[0,j] = 0.
    for segment in range(5):
        mid = (edges[segment] + edges[segment+1])*.5
        width = (edges[segment+1] - edges[segment])/FS
        for j in range(4):
            signs[segment,j] = 1. if (mid-phase[j]/(2.*np.pi)) % 1. < .5 else -1.
        for j in range(4):
            applied = 0.
            for p in range(4):
                applied += B[j,p]*v[p]*signs[segment,p]
            current[segment+1,j] = current[segment,j] + applied*width
    for j in range(4):
        offset = current[5,j]/2.
        rms[j] = 0.
        for k in range(6):
            current[k,j] -= offset
            if edges[k] == locations[j]:
                comm[j] = pos[j]*current[k,j]
        for k in range(5):
            a, b = current[k,j], current[k+1,j]
            rms[j] += 2./3.*(edges[k+1]-edges[k])*(a*a+a*b+b*b)
        rms[j] = np.sqrt(rms[j])


@njit(cache=True)
def chip_losses(edges, current, volts, comm, temperature, rds, etable, loss):
    w0 = .5*(1.-np.sqrt(.6))
    w2 = 1.-w0
    for port in range(4):
        t = temperature[port]
        pcond = 0.
        for k in range(5):
            a = current[k,port]
            b = current[k+1,port]
            di = b-a
            u, v, w = a+w0*di, a+.5*di, a+w2*di
            integral = (5.*u*u*interpolate2(rds,t,u) + 8.*v*v*interpolate2(rds,t,v)
                        + 5.*w*w*interpolate2(rds,t,w))/18.
            pcond += (edges[k+1]-edges[k])*integral
        loss[port] = pcond + interpolate_edge(etable, t, comm[port], volts[port])


@njit(cache=True)
def electrothermal_record(states, phases, dt, rds, table, rf, tau, pole, sink, ambient):
    n = len(states)
    currents = np.empty((n,4))
    heat = np.empty((n,4))
    diss = np.empty((n,4))
    edge_amp = np.empty((n,4))
    corners = np.empty(6)
    loc = np.empty(4)
    pos = np.empty(4)
    sign = np.empty((5,4))
    wave = np.empty((6,4))
    p = np.empty(4)
    v = np.empty(4)
    shift = np.empty(4)
    decay = np.exp(-dt/tau)
    shared = np.exp(-dt/180.)
    tg = ambient + sink + np.sum(pole,axis=1)
    for j in range(n):
        v[0] = 800.
        shift[0] = 0.
        for i in range(3):
            v[i+1] = states[j,i]
            shift[i+1] = phases[j,i]
        magnetic_cycle(shift,v,corners,loc,pos,wave,sign,currents[j],edge_amp[j])
        if (min(v) < 760. or max(v) > 840. or np.max(np.abs(wave)) > 48. or
                min(tg)<20. or max(tg)>150.):
            raise ValueError("Device table enclosure exceeded; expand and revalidate physical grid.")
        for iteration in range(10):
            chip_losses(corners,wave,v,edge_amp[j],tg,rds,table,p)
            proposed_sink = shared*sink+(1.-shared)*.045*4.*p.sum()
            err = 0.
            for i in range(4):
                new_t = ambient+proposed_sink
                for h in range(len(rf)):
                    new_t += pole[i,h]*decay[h] + rf[h]*(1.-decay[h])*p[i]
                err = max(err,abs(new_t-tg[i]))
                tg[i] = new_t
            if err < 2.e-6:
                break
        else:
            raise ValueError("Per-sample junction-temperature fixed point failed.")
        sink = proposed_sink
        for i in range(4):
            for h in range(len(rf)):
                pole[i,h] = pole[i,h]*decay[h]+rf[h]*(1.-decay[h])*p[i]
            heat[j,i] = tg[i]
            diss[j,i] = p[i]
    return currents, heat, diss, edge_amp, sink

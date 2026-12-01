"""L-stable nonlinear three-port bus integration with exact elimination of nine states."""
import numpy as np
from stack_emt import njit
from electrical import B, CELLS, FS, C, TAUL, TAUS, KP, KI, VDC


@njit(cache=True)
def winding_injection(phase, volts, gain, output, dphase, dv):
    # State-dependent SPS multiport current and its exact differentiable branch.
    for i in range(3):
        output[i] = 0.
        for j in range(3):
            dphase[i, j] = 0.
            dv[i, j] = 0.
    for i in range(3):
        for j in range(4):
            if j == i+1:
                continue
            if j == 0:
                other = 0.
                vector = VDC
            else:
                other = phase[j-1]
                vector = volts[j-1]
            d = phase[i] - other
            g = gain[i+1, j]
            law = d * (1. - abs(d) / np.pi)
            slope = g * vector * (1. - 2. * abs(d) / np.pi)
            output[i] += g * vector * law
            dphase[i, i] += slope
            if j != 0:
                dphase[i, j-1] -= slope
                dv[i, j-1] += g * law


@njit(cache=True)
def actual_phase(x, feedforward, phase):
    for j in range(3):
        target = feedforward[j] + KP[j] * (VDC-x[j]) + KI[j] * x[j+3]
        phase[j] = min(.85, max(-.85, target))


@njit(cache=True)
def rhs(x, load_w, battery_w, feedforward, gain, out, work):
    phase, current = work[0], work[1]
    actual_phase(x, feedforward, phase)
    winding_injection(phase, x[:3], gain, current, work[2:5], work[5:8])
    for j in range(3):
        error = VDC-x[j]
        raw = feedforward[j] + KP[j]*error + KI[j]*x[j+3]
        out[j] = (current[j] - x[j+6] + x[j+9])/C[j]
        out[j+3] = error + (phase[j]-raw)/KP[j]
        out[j+6] = (load_w[j]/x[j]-x[j+6])/TAUL[j]
        out[j+9] = (battery_w[j]/x[j]-x[j+9])/TAUS[j]


@njit(cache=True)
def solve_three(a, rhs, answer):
    # Pivoted Gaussian elimination on this 3x3 physical Schur complement.
    for k in range(3):
        pivot = k
        for r in range(k+1, 3):
            if abs(a[r,k]) > abs(a[pivot,k]):
                pivot = r
        if abs(a[pivot,k]) < 1e-12:
            return False
        if pivot != k:
            for c in range(k,3):
                a[k,c], a[pivot,c] = a[pivot,c], a[k,c]
            rhs[k], rhs[pivot] = rhs[pivot], rhs[k]
        for r in range(k+1,3):
            multiple = a[r,k]/a[k,k]
            for c in range(k+1,3):
                a[r,c] -= multiple*a[k,c]
            rhs[r] -= multiple*rhs[k]
    for k in range(2,-1,-1):
        residual = rhs[k]
        for c in range(k+1,3):
            residual -= a[k,c]*answer[c]
        answer[k] = residual/a[k,k]
    return True


@njit(cache=True)
def implicit_stage(base, weight, u, battery, phi0, gain, state, work):
    phi, currents = work[0], work[1]
    jphi, jv = work[2:5], work[5:8]
    slope, residual, correction = work[8], work[9], work[10]
    matrix = work[11:14]
    for iteration in range(12):
        for j in range(3):
            v = state[j]
            if not 450. < v < 1150.:
                return -1
            error = VDC-v
            z = base[3+j]+weight*error
            ph = phi0[j]+KP[j]*error+KI[j]*z
            saturation = min(.85, max(-.85, ph))
            if ph != saturation:
                z = (base[3+j]+weight*(saturation-phi0[j])/KP[j])/(1.+weight*KI[j]/KP[j])
                slope[j] = 0.
            else:
                slope[j] = -KP[j]-KI[j]*weight
            state[3+j] = z
            phi[j] = saturation
            state[j+6] = (TAUL[j]*base[j+6]+weight*u[j]/v)/(TAUL[j]+weight)
            state[j+9] = (TAUS[j]*base[j+9]+weight*battery[j]/v)/(TAUS[j]+weight)
        winding_injection(phi, state[:3], gain, currents, jphi, jv)
        max_resid = 0.
        for j in range(3):
            v = state[j]
            residual[j] = base[j]+weight*(currents[j]-state[j+6]+state[j+9])/C[j]-v
            max_resid = max(max_resid, abs(residual[j]))
            for col in range(3):
                matrix[j,col] = -weight*(jv[j,col]+jphi[j,col]*slope[col])/C[j]
            incremental = weight*(u[j]/(TAUL[j]+weight)-battery[j]/(TAUS[j]+weight))/v**2
            matrix[j,j] += 1.-weight*incremental/C[j]
        if max_resid < 2.e-9:
            return iteration+1
        if not solve_three(matrix, residual, correction):
            return -2
        for j in range(3):
            state[j] += correction[j]
    return -3


@njit(cache=True)
def step_trbdf(state, load, battery, feedforward, dt, scratch, work, gain):
    gamma = 2.-np.sqrt(2.)
    a = .5*gamma*dt
    beta = (1.-gamma)/(2.-gamma)*dt
    original, force, base = scratch[0], scratch[1], scratch[2]
    original[:] = state
    rhs(state, load, battery, feedforward, gain, force, work)
    for i in range(12):
        base[i] = original[i]+a*force[i]
    k = implicit_stage(base, a, load, battery, feedforward, gain, state, work)
    if k < 0:
        return k
    mix = 1./(gamma*(2.-gamma))
    for i in range(12):
        base[i] = mix*state[i]+(1.-mix)*original[i]
    l = implicit_stage(base, beta, load, battery, feedforward, gain, state, work)
    if l < 0:
        return l
    return k+l


@njit(cache=True)
def advance_record(initial, loads, battery, feedforward, sample_dt, substeps):
    gain = -CELLS*B/(2.*np.pi*FS)
    state = initial.copy()
    fine_dt = sample_dt/substeps
    history = np.empty((loads.shape[0],12))
    phases = np.empty((loads.shape[0],3))
    scratch = np.empty((3,12))
    work = np.empty((14,3))
    max_iterations = 0
    for k in range(loads.shape[0]):
        for j in range(substeps):
            iterations = step_trbdf(state, loads[k], battery, feedforward, fine_dt,
                                    scratch, work, gain)
            if iterations < 0:
                raise ValueError("TR-BDF2 nonlinear stage failed at operating point.")
            max_iterations = max(max_iterations, iterations)
        history[k] = state
        actual_phase(state, feedforward, phases[k])
    return history, phases, max_iterations


def dop853_reference(initial, loads, battery, feedforward, sample_dt):
    """Independent adaptive reference with breakpoints aligned to actual sampled commands."""
    from electrical import BusModel
    from scipy.integrate import solve_ivp
    base = BusModel(loads[0], battery)
    base.phi = np.asarray(feedforward)
    state = np.asarray(initial).copy()
    history = []
    for actual in loads:
        perturb = np.r_[actual-base.p, np.zeros(3)]
        def differential(t, x):
            return base.rhs(t, x, lambda _: perturb)
        s = solve_ivp(differential, (0., sample_dt), state, method="DOP853",
                      rtol=2e-10, atol=2e-11, max_step=sample_dt/6.)
        if not s.success:
            raise RuntimeError(s.message)
        state = s.y[:,-1]
        history.append(state)
    return np.array(history)

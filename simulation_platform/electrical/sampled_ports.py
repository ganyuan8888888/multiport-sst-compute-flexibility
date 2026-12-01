"""Sample-and-hold multiport response, sideband loss and constrained storage recourse."""
from dataclasses import dataclass, replace
import numpy as np
from scipy.linalg import expm, block_diag
from scipy.optimize import minimize, LinearConstraint

from electrical import B, C, CELLS, FS, KI, KP, TAUL, TAUS, VDC, BusModel


def odd_power(angle):
    d = np.asarray(angle)
    return d * (1. - abs(d) / np.pi)


def odd_derivative(angle):
    return 1. - 2 * abs(angle) / np.pi


def port_derivatives(phi, volts, inv=B, switching_hz=FS, cells=CELLS):
    """Voltage-port current, phase Jacobian, voltage Jacobian in SI units."""
    phase = np.r_[0., phi]
    v = np.r_[VDC, volts]
    coupling = -cells * inv / (2 * np.pi * switching_hz)
    k = coupling.copy()
    np.fill_diagonal(k, 0.)
    angle = phase[:, None] - phase[None, :]
    h = odd_power(angle)
    weighted = k * v[None, :] * odd_derivative(angle)
    current = (k * h) @ v
    dphi = np.diag(weighted.sum(axis=1)) - weighted
    dv = k * h
    return current[1:], dphi[1:, 1:], dv[1:, 1:]


def state_matrices(pload, storage, phi, volts):
    _, j, g = port_derivatives(phi, volts)
    ident = np.eye(3)
    zero = np.zeros((3, 3))
    c_inv = np.diag(1 / C)
    a = np.block([
        [c_inv @ (g - j @ np.diag(KP)), c_inv @ j @ np.diag(KI), -c_inv, c_inv],
        [-ident, zero, zero, zero],
        [-np.diag(pload / volts**2 / TAUL), zero, -np.diag(1 / TAUL), zero],
        [-np.diag(storage / volts**2 / TAUS), zero, zero, -np.diag(1 / TAUS)],
    ])
    b = np.zeros((12, 6))
    b[6:9, :3] = np.diag(1 / (volts * TAUL))
    b[9:12, 3:] = np.diag(1 / (volts * TAUS))
    return a, b


@dataclass
class HoldSystem:
    A: np.ndarray
    B: np.ndarray
    sample_seconds: float

    @classmethod
    def discretize(cls, a, b, period):
        if period <= 0. or not np.isfinite(period):
            raise ValueError("Sample period must be positive.")
        n, u = b.shape
        joint = np.zeros((n + u, n + u))
        joint[:n, :n] = a
        joint[:n, n:] = b
        discrete = expm(joint * period)
        return cls(discrete[:n, :n], discrete[:n, n:], period)

    def gain(self, frequencies):
        z = np.exp(2j * np.pi * np.asarray(frequencies) * self.sample_seconds)
        return np.asarray([np.linalg.solve(zz * np.eye(len(self.A)) - self.A, self.B)
                           for zz in np.atleast_1d(z)])

    def advance(self, commands, initial):
        command = np.asarray(commands)
        state = np.asarray(initial).copy()
        trace = np.zeros((len(command) + 1, len(state)),
                         dtype=np.result_type(initial, command))
        trace[0] = state
        for k, x in enumerate(command):
            state = self.A @ state + self.B @ x
            trace[k + 1] = state
        return trace

    def periodic(self, command):
        zero_response = self.advance(command, np.zeros(len(self.A)))[-1]
        monodromy = np.linalg.matrix_power(self.A, len(command))
        start = np.linalg.solve(np.eye(len(self.A)) - monodromy, zero_response)
        return self.advance(command, start)

    def transient_plus_periodic(self, commands, known_initial):
        particular = self.periodic(commands)
        hom = self.advance(np.zeros_like(commands), known_initial - particular[0])
        return particular + hom


def rms_coefficients(record):
    """One-sided RMS phasors. DC and even-length Nyquist bins have unit weight."""
    values = np.asarray(record)
    f = np.fft.rfft(values, axis=0) / len(values)
    f[1:] *= np.sqrt(2.)
    if len(values) % 2 == 0:
        f[-1] /= np.sqrt(2.)
    return f


def real_channels(h):
    return np.block([[h.real, -h.imag], [h.imag, h.real]])


def as_real(x):
    return np.r_[x.real, x.imag]


def as_complex(x):
    real, imag = np.split(x, 2)
    return real + 1j * imag


def rms_reconstruction(frequencies, samples):
    exponent = np.exp(2j * np.pi * np.array(samples)[:, None] * frequencies)
    return np.sqrt(2.) * np.column_stack([exponent.real, -exponent.imag])


def sideband_gain(model, f, orders=63, hold=None):
    """Harmonic perturbation of the coupled inductor currents at both sidebands."""
    if not 0 < f < FS / 2:
        raise ValueError("A positive subcarrier frequency is required.")
    if hold is None:
        hvolts = model.fr(f)
        phase_gain = -np.diag(KP + KI / (2j * np.pi * f)) @ hvolts
    else:
        hstate = hold.gain([f])[0]
        hvolts = hstate[:3]
        phase_gain = -np.diag(KP) @ hvolts + np.diag(KI) @ hstate[3:6]
    volts = np.r_[VDC, model.v]
    phase = np.r_[0., model.phi]
    dvolts = np.vstack([np.zeros((1, 6)), hvolts])
    dphase = np.vstack([np.zeros((1, 6)), phase_gain])
    rows = []
    for n in range(1, orders + 1, 2):
        for sign in (1, -1):
            k = n * sign
            base = 2 * volts * np.exp(-1j * k * phase) / (1j * np.pi * k)
            dvoltage = base[:, None] * (dvolts / volts[:, None] - 1j * k * dphase)
            di = (B @ dvoltage) / (2j * np.pi * (k * FS + f))
            rows.append(di)
    return np.concatenate(rows)


def loss_factor(model, frequency, resistance, orders=63, hold=None):
    resistance = np.asarray(resistance)
    if resistance.shape != (4,) or np.min(resistance) < 0.:
        raise ValueError("Four nonnegative winding-equivalent resistances are required.")
    h = sideband_gain(model, frequency, orders, hold)
    scale = np.tile(np.sqrt(CELLS * resistance), len(h) // 4)
    return scale[:, None] * h


def positive_residual(g, load, rank_tolerance=None):
    """SVD projection of port load onto the orthogonal complement of BES range."""
    a, d = g[:, 3:], g[:, :3] @ load
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    tol = np.finfo(float).eps * max(a.shape) * s[0] if rank_tolerance is None else rank_tolerance
    keep = s > tol
    projected = u[:, keep].conj().T @ d
    coeff = -vh[keep].conj().T @ (projected / s[keep])
    residual = d - u[:, keep] @ projected
    return float(np.vdot(residual, residual).real), coeff


def aggregate_bound(g, load):
    h = g[:, :3]
    gram = h.conj().T @ h
    ones = np.ones(3)
    mean_factor = float((ones @ gram @ ones).real / 9.)
    approx_gram = mean_factor * np.outer(ones, ones)
    exact = np.linalg.norm(h @ load)**2
    approximate = mean_factor * abs(load.sum())**2
    bound = np.max(abs(np.linalg.eigvalsh(gram - approx_gram))) * np.linalg.norm(load)**2
    return exact, approximate, float(bound)


@dataclass
class StorageWindow:
    frequencies: np.ndarray
    duration: float
    base_power_w: np.ndarray
    limit_w: np.ndarray
    initial_kwh: np.ndarray
    lower_kwh: np.ndarray
    upper_kwh: np.ndarray
    ramp_w_per_s: np.ndarray
    bandwidth_hz: np.ndarray
    samples: int = 129

    def operators(self):
        if self.samples < 2 or min(self.frequencies) <= 0.:
            raise ValueError("Storage waveform validation requires finite positive frequencies.")
        f = np.asarray(self.frequencies)
        if np.max(np.abs(f * self.duration - np.rint(f * self.duration))) > 1e-10:
            raise ValueError("Frequencies must be harmonics of the fast recourse window.")
        t = np.arange(self.samples) * self.duration / self.samples
        basis = np.exp(2j * np.pi * t[:, None] * f)
        ncomplex = len(f) * 3
        power = np.zeros((len(t) * 3, 2 * ncomplex))
        derivative = np.zeros_like(power)
        energy = np.zeros_like(power)
        for port in range(3):
            ix = np.arange(port, ncomplex, 3)
            sl = np.arange(port, len(t) * 3, 3)
            response = 1 / (1 + 1j * f / self.bandwidth_hz[port])
            act = basis * response
            slope = act * (2j * np.pi * f)
            integral = (basis - 1) * response / (2j * np.pi * f)
            for mat, sens in ((power, act), (derivative, slope), (energy, -integral / 3.6e6)):
                mat[np.ix_(sl, ix)] = np.sqrt(2.) * sens.real
                mat[np.ix_(sl, ix + ncomplex)] = -np.sqrt(2.) * sens.imag
        return t, power, derivative, energy

    def bounds(self):
        t, power, derivative, energy = self.operators()
        reps = (len(t), 1)
        p0 = np.tile(self.base_power_w, reps).ravel()
        cap = np.tile(self.limit_w, reps).ravel()
        ramp = np.tile(self.ramp_w_per_s, reps).ravel()
        e0 = self.initial_kwh[None, :] - t[:, None] * self.base_power_w[None, :] / 3.6e6
        # A separate fast energy account integrates converter output at unity efficiency.
        # Day-scale battery charge/discharge losses are modeled by the dispatch SOC ledger.
        lower = np.r_[-cap - p0, -ramp, (self.lower_kwh - e0).ravel()]
        upper = np.r_[cap - p0, ramp, (self.upper_kwh - e0).ravel()]
        return np.vstack([power, derivative, energy]), lower, upper


def constrained_spectrum(factors, demand, window, continuous_points=2049):
    frequencies = window.frequencies
    demand = np.asarray(demand)
    if demand.shape != (len(frequencies), 3):
        raise ValueError("Interleaved load phasors must match the three-port frequency grid.")
    hx = block_diag(*[g[:, 3:] for g in factors])
    disturbance = np.concatenate([g[:, :3] @ x for g, x in zip(factors, demand)])
    # Command follows a first-order bandwidth constraint only once. The stress factors
    # already map a storage command through its physical current loop in BusModel.
    objective_matrix = real_channels(hx)
    offset = as_real(disturbance)
    mat, lower, upper = window.bounds()
    scale = float(max(np.max(np.abs(demand)), 1.))
    objective_matrix *= scale
    weights = np.maximum(np.max(np.abs(mat), axis=1) * scale, 1e-12)
    constraints = LinearConstraint(mat * scale / weights[:, None], lower / weights, upper / weights)
    gram = objective_matrix.T @ objective_matrix
    grad0 = objective_matrix.T @ offset
    base = max(float(offset @ offset), 1e-12)
    def cost(x):
        err = offset + objective_matrix @ x
        return .5 * np.dot(err, err) / base
    def gradient(x):
        return (gram @ x + grad0) / base
    dim = 2 * len(frequencies) * 3
    res = minimize(cost, np.zeros(dim), jac=gradient, constraints=[constraints],
                   method="SLSQP",
                   options=dict(maxiter=220, ftol=2e-12))
    if not res.success:
        raise RuntimeError("Fast compensation recourse failed: " + res.message)
    command = as_complex(res.x * scale).reshape((-1, 3))
    from continuous_reserve import continuous_scale
    scale_back, binding = continuous_scale(window, command, points=continuous_points)
    command *= scale_back
    actual = sum(np.linalg.norm(g @ np.r_[x, u])**2 for g, x, u in zip(factors, demand, command))
    ideal = sum(positive_residual(g, x)[0] for g, x in zip(factors, demand))
    if actual < ideal - 1e-8 * max(base, 1.):
        raise ArithmeticError("Physical recourse undercut the unconstrained projection.")
    fine = replace(window, samples=8 * window.samples)
    af, lf, uf = fine.bounds()
    use = af @ as_real(command.ravel())
    violation = max(0., float(np.max(lf - use)), float(np.max(use - uf)))
    return command, dict(no_compensation_W=base, constrained_loss_W=float(actual),
                         projection_floor_W=float(ideal), iterations=int(res.nit),
                         continuous_scaling=scale_back, binding_guard=binding,
                         validation_residual_mixed_units=violation)

"""Multiport copper-loss spectra of measured task records and phase-sensitive mission replay."""
from dataclasses import dataclass

import numpy as np
from scipy.signal.windows import dpss
from threadpoolctl import threadpool_limits

from electrical import B, CELLS, FS, KI, KP, R_WIND, VDC, BusModel
from inputs import OUT
from mission_waves import MissionWaves
from sampled_ports import loss_factor


@dataclass(frozen=True)
class HarmonicLedger:
    resistance: np.ndarray
    highest_odd: int

    def orders(self):
        if self.highest_odd < 1 or self.highest_odd % 2 == 0:
            raise ValueError("Last carrier order must be odd")
        positive = np.arange(1, self.highest_odd + 1, 2)
        return np.stack([positive, -positive], axis=1).ravel()

    def terminal_metric(self):
        weighted = np.sqrt(CELLS * self.resistance)[:, None] * B[:, 1:]
        return weighted.T @ weighted

    def losses(self, plant, frequencies):
        f = np.asarray(frequencies, dtype=float)
        if np.any(f <= 0.) or np.any(f > .5 * FS):
            raise ValueError("Subcarrier frequency needed for both spectral sidebands")
        s = 2j * np.pi * f
        jacobian = s[:, None, None] * np.eye(len(plant.A)) - plant.A
        forcing = np.broadcast_to(plant.B[:, :3], jacobian.shape[:1] + (12, 3))
        transfer = np.linalg.solve(jacobian, forcing)[:, :3, :]
        order = self.orders()[:, None, None]
        phasor = (2 * plant.v[None, None, :] / (np.pi * 1j * order)
                  * np.exp(-1j * order * plant.phi[None, None, :]))
        pi_gain = KP[None, :] + KI[None, :] / s[:, None]
        drive = phasor * (1. / plant.v + 1j * order * pi_gain[None, :, :])
        drive /= 2j * np.pi * (order * FS + f[None, :, None])
        sidebands = np.einsum("nfp,nfq->fpq", drive.conj(), drive)
        winding = sidebands * self.terminal_metric()[None, :, :]
        K = np.swapaxes(transfer.conj(), 1, 2) @ winding @ transfer
        asym = np.max(abs(K - K.swapaxes(1, 2).conj()))
        if asym > 3.e-12 * np.max(abs(K)):
            raise ArithmeticError("Loss form lost Hermitian symmetry")
        return .5 * (K + K.swapaxes(1, 2).conj())

    def reference_error(self, plant, frequency, reduced):
        fuller = loss_factor(plant, float(frequency), self.resistance, orders=self.highest_odd)[:, :3]
        check = fuller.conj().T @ fuller
        return np.linalg.norm(reduced - check) / np.linalg.norm(check)


@dataclass(frozen=True)
class SpectralWindow:
    n: int
    dt: float
    time_bandwidth: float
    tapers: int

    def frequency(self):
        return np.fft.rfftfreq(self.n, self.dt)[1:]

    def analysis_windows(self):
        values, ratios = dpss(self.n, self.time_bandwidth, Kmax=self.tapers, return_ratios=True)
        energy = np.sum(values ** 2, axis=-1)
        if np.max(abs(energy - 1.)) > 1.e-9:
            raise ArithmeticError("Energy normalization of Slepian tapers failed")
        weights = ratios / ratios.sum()
        return values, weights

    def transform(self, chunks, tapers):
        records = np.asarray(chunks)
        if records.ndim != 3 or records.shape[1:] != (self.n, 3):
            raise ValueError("Expected window, time, port input")
        demeaned = records - records.mean(axis=1, keepdims=True)
        taper_signal = demeaned[:, None] * tapers[None, :, :, None]
        spectrum = np.fft.rfft(taper_signal, axis=2) / np.sqrt(self.n)
        one_sided = np.full(spectrum.shape[2], np.sqrt(2.))
        one_sided[0] = 1.
        if self.n % 2 == 0:
            one_sided[-1] = 1.
        spectrum *= one_sided[None, None, :, None]
        lhs = np.sum(abs(spectrum) ** 2, axis=2)
        rhs = np.sum(taper_signal ** 2, axis=2)
        if np.max(abs(lhs - rhs)) > 8.e-12 * max(1., rhs.max()):
            raise ArithmeticError("Multitaper spectra fail Parseval verification")
        return spectrum[:, :, 1:, :]

    def cross_matrix(self, chunks, tapers, weights):
        z = self.transform(chunks, tapers)
        # For a block-averaged cost p^H K p the spectral matrix is E[p p^H].
        return np.einsum("k,wkfi,wkfj->fij", weights, z, z.conj(), optimize=True) / len(chunks)


@dataclass(frozen=True)
class FractionalBands:
    edges: np.ndarray

    @classmethod
    def from_bins(cls, frequency, bands_per_octave=4):
        df = frequency[0]
        # Adjacent edge indices have at least one measured FFT bin each.
        nominal = df * 2 ** (np.arange(1 + int(np.ceil(np.log2(frequency[-1] / df) * bands_per_octave)))
                             / bands_per_octave)
        split = np.unique(np.r_[0, np.searchsorted(frequency, nominal), len(frequency)])
        left_edges = np.maximum(.5 * df, frequency[split[:-1]] - .5 * df)
        return cls(np.r_[left_edges, frequency[-1] + .5 * df])

    def summarize(self, f, estimates):
        index = np.searchsorted(self.edges, f, side="right") - 1
        if index.min() < 0 or index.max() >= len(self.edges) - 1:
            raise ArithmeticError("Some excitation bins have no physical band")
        out = np.zeros((len(self.edges) - 1,) + estimates.shape[1:])
        np.add.at(out, index, estimates)
        if not np.allclose(out.sum(axis=0), estimates.sum(axis=0), atol=1.e-12, rtol=1.e-9):
            raise ArithmeticError("Band integration lost spectral energy")
        return out

    def centers(self):
        return np.sqrt(self.edges[:-1] * self.edges[1:])


def applied_quadratic(metric, a, b):
    return np.einsum("kfi,fij,kfj->kf", a.conj(), metric, b, optimize=True)


def matched_surface():
    data = np.load(OUT / "matched_task_spectra.npz")
    values = data["dc_load"] * 1000.
    difference = values[1] - values[0]
    if np.max(abs(difference.sum(axis=1))) > 2.e-8:
        raise ArithmeticError("Counterfactual placements changed the aggregate trace")
    spectral = SpectralWindow(1000, .020, 2.5, 4)
    f = spectral.frequency()
    bands = FractionalBands.from_bins(f)
    tapers, weights = spectral.analysis_windows()
    harmonics = HarmonicLedger(R_WIND, 63)
    battery = data["storage_kW"] * 1000.
    centers = []
    local_states = []
    band_values = []
    total_losses = []
    probe_error = 0.
    balance_error = 0.
    # Same clock and the midpoint of the two matched placements for both perturbations.
    for index, start in enumerate(range(0, len(difference) - spectral.n + 1, 125)):
        end = start + spectral.n
        local = values[:, start:end]
        operating = local.mean(axis=(0, 1))
        plant = BusModel(operating, battery)
        metric = harmonics.losses(plant, f)
        if index % 14 == 0:
            for j in (1, 37, len(f) - 1):
                err = harmonics.reference_error(plant, f[j], metric[j])
                probe_error = max(probe_error, err)
        z1, z2 = spectral.transform(local, tapers)
        delta = z2 - z1
        # Incremental loss of the zero-sum direction, two individual losses and the cross term.
        zero_sum = applied_quadratic(metric, delta, delta).real
        loss1 = applied_quadratic(metric, z1, z1).real
        loss2 = applied_quadratic(metric, z2, z2).real
        cross = 2 * applied_quadratic(metric, z1, delta).real
        closure = abs(loss1 + zero_sum + cross - loss2).max()
        balance_error = max(balance_error, closure)
        density = weights @ zero_sum
        if density.min() < -1.e-16:
            raise ArithmeticError("Negative copper loss in a differential mode")
        band_values.append(bands.summarize(f, density))
        total_losses.append([weights @ val.sum(axis=1) for val in (loss1, loss2, zero_sum, cross)])
        local_states.append(operating / 1000.)
        centers.append((start + .5 * spectral.n) * spectral.dt)
    if probe_error > 2.e-8 or balance_error > 1.e-10:
        raise ArithmeticError((probe_error, balance_error))
    np.savez_compressed(OUT / "matched_hidden_bands.npz", seconds=centers, frequency=bands.centers(),
                        edges=bands.edges, band_W=band_values, four_loss_W=total_losses,
                        operating_kW=local_states, terminal_sum_error_W=abs(difference.sum(axis=1)).max(),
                        relative_gain_error=probe_error, signed_balance_W=balance_error)


class RelativePhaseTrial:
    def __init__(self, seconds=.080):
        self.delays = np.vstack((np.zeros(3), np.eye(3) * seconds))
        self.labels = ("Original clocks", "A delayed", "B delayed", "C delayed")

    def phased_cross_matrix(self, original, f, delay):
        phase = np.exp(-2j * np.pi * f[:, None] * delay)
        return original * phase[:, :, None] * phase[:, None, :].conj()

    def powers(self, K, spectral_matrix, f):
        phases = []
        baseline_diag = spectral_matrix.diagonal(axis1=1, axis2=2)
        for delay in self.delays:
            shifted = self.phased_cross_matrix(spectral_matrix, f, delay)
            diagonal = shifted.diagonal(axis1=1, axis2=2)
            if not np.allclose(baseline_diag, diagonal, rtol=8.e-13, atol=1.e-14):
                raise ArithmeticError("A phase change altered the per-port auto spectrum")
            quadratic = np.einsum("fij,fji->f", K, shifted)
            if np.max(abs(quadratic.imag)) > 1.e-12 or np.min(quadratic.real) < -1.e-15:
                raise ArithmeticError("Physical frequency-summed loss must be real and nonnegative")
            phases.append(quadratic.real)
        return np.asarray(phases)


def phase_mission(policy="M4",prefix=""):
    machine = MissionWaves(policy)
    ledger = HarmonicLedger(R_WIND, 63)
    spectral = SpectralWindow(500, machine.dt, 2., 3)
    f = spectral.frequency()
    tapers, weights = spectral.analysis_windows()
    bands = FractionalBands.from_bins(f, bands_per_octave=3)
    test = RelativePhaseTrial()
    z = np.zeros((288, len(test.labels), len(bands.edges) - 1))
    auto = np.zeros((288, len(f), 3))
    independent_loss = np.zeros((288, len(bands.edges) - 1))
    interference = np.zeros_like(z)
    transferred = np.zeros_like(independent_loss)
    aggregate_error = 0.
    direction = np.array([1., 0., -1.])
    ph_error = 0.
    for t in range(288):
        demand, _ = machine.slot(t)
        storage = 1000. * machine.day["battery"][t]
        numerical = BusModel(demand.mean(axis=0), storage)
        gain = ledger.losses(numerical, f)
        if t % 72 == 0:
            ph_error = max(ph_error, ledger.reference_error(numerical, f[70], gain[70]))
        pieces = np.stack([demand[i:i + spectral.n] for i in range(0, len(demand) - spectral.n + 1, spectral.n // 2)])
        spectral_matrix = spectral.cross_matrix(pieces, tapers, weights)
        # Both H100 banks have the same equipment and rack count. Exchange
        # their complete assignment over the entire day, including inference.
        # The B200 bank, physical battery commands, and total demand are retained.
        swapped = demand[:, [2, 1, 0]]
        aggregate_error = max(aggregate_error, abs(demand.sum(axis=1) - swapped.sum(axis=1)).max())
        if aggregate_error > 5.e-8:
            raise ArithmeticError("Swapping identical H100 banks changed total site power")
        differential_density = np.einsum("i,fij,j->f", direction, spectral_matrix, direction).real
        physical_gain = np.einsum("i,fij,j->f", direction, gain, direction).real
        if np.min(differential_density) < -1.e-7 or np.min(physical_gain) < 0.:
            raise ArithmeticError("Negative norm of a zero-aggregate assignment")
        transferred[t] = bands.summarize(f, differential_density * physical_gain)
        auto[t] = spectral_matrix.diagonal(axis1=1, axis2=2).real
        losses = test.powers(gain, spectral_matrix, f)
        z[t] = bands.summarize(f, losses.T).T
        diagonal_power = gain.diagonal(axis1=1, axis2=2).real * auto[t]
        independent_loss[t] = bands.summarize(f, diagonal_power.sum(axis=1))
        interference[t] = z[t] - independent_loss[t]
        if np.max(abs(interference[t])) > z[t].max() + independent_loss[t].max():
            raise ArithmeticError("Invalid cross-term bound")
    if ph_error > 2.e-8:
        raise ArithmeticError("Condensed sideband calculation failed the direct reference")
    np.savez_compressed(OUT / (prefix+"phase_interaction_mission.npz"), hours=(np.arange(288) + .5) / 12.,
                        band_W=z, edges=bands.edges, independent_W=independent_loss, interaction_W=interference,
                        port_power_W2=auto, freqs=f, delays=test.delays,
                        labels=test.labels, relative_gain_error=ph_error, hidden_W=transferred,
                        sum_error_W=aggregate_error, band_center_Hz=bands.centers())


def resolved_assignment_mission(policy="M4", prefix=""):
    machine = MissionWaves(policy)
    spectral = SpectralWindow(2000, machine.dt, 2., 3)
    f = spectral.frequency()
    tapers, weights = spectral.analysis_windows()
    direction = np.array([1., 0., -1.])
    harmonics = HarmonicLedger(R_WIND, 63)
    out = []
    errs = []
    for t in range(288):
        signal, _ = machine.slot(t)
        reversed_ports = signal[:, [2, 1, 0]]
        residual = reversed_ports - signal
        errors = [np.max(abs(residual.sum(axis=1)))]
        if errors[0] > 2.e-8:
            raise ArithmeticError("Port-exchange demand failed aggregate invariance")
        model = BusModel(signal.mean(axis=0), 1000. * machine.day["battery"][t])
        metric = harmonics.losses(model, f)
        influence = np.einsum("i,fij,j->f", direction, metric, direction).real
        chunks = np.stack([residual[i:i + spectral.n] for i in range(0,len(signal)-spectral.n+1,500)])
        spectra = spectral.transform(chunks, tapers)
        errors.append(np.abs(spectra.sum(axis=-1)).max())
        watts = np.einsum("k,wkf,f->f", weights, abs(spectra[:,:,:,0])**2, influence) / len(chunks)
        if watts.min() < 0. or errors[-1] > 2.e-7:
            raise ArithmeticError("The paired perturbation has invalid spectral energy")
        # Each disjoint 0.05-Hz band integrates two absolutely normalized Fourier bins.
        out.append(watts.reshape(-1,2).sum(axis=1))
        errs.append(errors)
    np.savez_compressed(OUT / (prefix+"resolved_daily_hidden_loss.npz"), hour=(np.arange(288)+.5)/12.,
                        band_center_Hz=f.reshape(-1,2).mean(1),band_W=out,
                        conservation_W=errs,bin_width_Hz=f[0],window_s=spectral.n*spectral.dt)


if __name__ == "__main__":
    import sys
    stages = {"paired": matched_surface, "clocks": phase_mission, "daily": resolved_assignment_mission}
    with threadpool_limits(1):
        for stage in sys.argv[1:] or stages:
            stages[stage]()
            print(stage, flush=True)

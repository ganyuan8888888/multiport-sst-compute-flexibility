"""Place held-out power records on the actual server-gang schedule at their sampling rate."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from checkpoints import read_plan
from mission import templates
from inputs import OUT


@dataclass(frozen=True)
class JobSignal:
    origin: int
    port: int
    start: int
    length: int
    servers: int
    checkpoint: int
    record: str
    offset: int
    inter_node_lags: tuple

    def amplitude(self, age):
        if age == 0:
            return .72
        return .65 if (age + 1) % self.checkpoint == 0 else 1.


class MissionWaves:
    seconds = 300.
    dt = .020
    count = 15000

    def __init__(self, method):
        self.day = dict(np.load(OUT / f"day_{method}.npz"))
        source = templates()
        self.samples = {key: source[key].copy() * 1000. / .955 for key in source.files}
        source.close()
        self.signals = [[] for _ in range(288)]
        for job in read_plan(method):
            seed = int.from_bytes(sha256((job.origin + str(job.index)).encode()).digest()[:8], "little")
            hardware = ("H100", "B200", "H100")[job.port]
            name = hardware + str(seed % 4)
            buffer = self.samples[name]
            lags = tuple((seed // 113 + node * 7) % 29 for node in range(job.servers))
            entry = JobSignal(job.index, job.port, job.start_slot, job.duration,
                              job.servers, job.checkpoint_slots, name, (seed // 11) % len(buffer), lags)
            for age in range(job.duration):
                self.signals[job.start_slot + age].append(entry)

    def slot(self, slot):
        values = np.zeros((self.count, 3))
        ticks = np.arange(self.count)
        wrapped = 0
        nodes = 0
        for job in self.signals[slot]:
            age = slot - job.start
            record = self.samples[job.record]
            start = (job.offset + self.count * age) % len(record)
            amplitude = job.amplitude(age)
            for lag in job.inter_node_lags:
                ix = ticks + start + lag
                if ix[-1] >= len(record):
                    wrapped += 1
                nodes += 1
                original = record[ix % len(record)]
                # Source supplies the fast waveform, the independently scheduled
                # 5-minute electrical load supplies its DC component.
                values[:, job.port] += amplitude * (original - original.mean())
        base = self.day["load"][slot] * 1000.
        values += base
        if np.any(values <= 0) or np.max(abs(values.mean(axis=0) - base)) > 2e-7:
            raise ArithmeticError("Measured power embedding lost the aggregate energy ledger.")
        return values, (wrapped, nodes)


class SpectralAccumulator:
    def __init__(self, dt, bands):
        self.dt = float(dt)
        self.bands = tuple(bands)

    def continuous_band_energy(self, trace):
        n = len(trace)
        spectrum = np.fft.rfft(trace - trace.mean(axis=0), axis=0) / n
        frequency = np.fft.rfftfreq(n, self.dt)
        weights = np.full(len(frequency), 2.)
        weights[0] = 1.
        if n % 2 == 0:
            weights[-1] = 1.
        density = abs(spectrum)**2 * weights[:,None]
        variance = np.var(trace, axis=0)
        if np.max(abs(density.sum(axis=0) - variance)) > 2e-10 * max(1., variance.max()):
            raise ArithmeticError("Parseval check failed for the full 5-minute record.")
        allocated = []
        for lo, hi in self.bands:
            allocated.append(density[(frequency >= lo) & (frequency < hi)].sum(axis=0))
        return np.asarray(allocated)

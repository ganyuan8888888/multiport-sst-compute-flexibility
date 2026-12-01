"""Online rainflow with exact carryover of unfinished cycles and compensated damage."""
from dataclasses import dataclass, field
import numpy as np
from thermal import relative_range


@dataclass
class CycleLedger:
    ranges: np.ndarray = field(default_factory=lambda:np.r_[0., np.geomspace(.001, 45., 32), np.inf])
    means: np.ndarray = field(default_factory=lambda:np.r_[-np.inf, np.arange(30., 110., 2.), np.inf])
    stack: list = field(default_factory=list)
    last: float = None
    direction: int = 0
    accumulated: float = 0.
    correction: float = 0.
    count: float = 0.
    largest: float = 0.
    sealed: bool = False

    def __post_init__(self):
        self.hist = np.zeros((len(self.ranges)-1, len(self.means)-1))
        self.damage_by_bin = self.hist.copy()

    def count_cycle(self, first, second, multiplicity):
        a = abs(second-first)
        if a == 0:
            return
        m = (first+second)*.5
        j = min(len(self.ranges)-2, int(np.searchsorted(self.ranges,a,side="right"))-1)
        k = min(len(self.means)-2, int(np.searchsorted(self.means,m,side="right"))-1)
        damage = multiplicity*relative_range(a,m)
        y = damage-self.correction
        fresh = self.accumulated+y
        self.correction = (fresh-self.accumulated)-y
        self.accumulated = fresh
        self.hist[j,k] += multiplicity
        self.damage_by_bin[j,k] += damage
        self.count += multiplicity
        self.largest = max(self.largest,a)

    def reversal(self, t):
        self.stack.append(float(t))
        while len(self.stack) >= 3:
            a,b,c = self.stack[-3:]
            if abs(c-b) < abs(b-a):
                break
            if len(self.stack) == 3:
                self.count_cycle(a,b,.5)
                self.stack.pop(0)
            else:
                self.count_cycle(a,b,1.)
                self.stack[-3:] = [c]

    def append(self, values):
        if self.sealed:
            raise ValueError("A finalized thermal ledger cannot accept a new trajectory.")
        data = np.asarray(values)
        if data.ndim != 1 or not len(data):
            return
        unique = data[np.r_[True, np.diff(data)!=0.]]
        if self.last is None:
            self.reversal(unique[0])
            self.last = float(unique[0])
        series = np.r_[self.last, unique]
        series = series[np.r_[True, np.diff(series)!=0.]]
        if len(series) < 2:
            return
        sign = np.sign(np.diff(series))
        if self.direction and sign[0] != self.direction:
            self.reversal(series[0])
        for t in series[1:-1][sign[:-1]!=sign[1:]]:
            self.reversal(t)
        self.direction = int(sign[-1])
        self.last = float(series[-1])

    def finish(self):
        if self.sealed:
            return self.accumulated
        if self.last is not None and (not len(self.stack) or self.stack[-1]!=self.last):
            self.reversal(self.last)
        for a,b in zip(self.stack,self.stack[1:]):
            self.count_cycle(a,b,.5)
        self.sealed = True
        if abs(self.damage_by_bin.sum()-self.accumulated) > 2e-12*max(1.,self.accumulated):
            raise ArithmeticError("Binned fatigue index differs from its independent sum.")
        return self.accumulated

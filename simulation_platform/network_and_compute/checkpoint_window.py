"""Conservation of distributed write transactions in a prescribed time window."""
import numpy as np
import pandas as pd
from inputs import OUT


def checkpoint_window(method, first_slot, number, seconds_per_bin):
    log = pd.read_csv(OUT / f"checkpoints_{method}.csv")
    start = first_slot * 300.
    edges = start + np.arange(number + 1) * seconds_per_bin
    registered = log.ready_s.to_numpy()
    committed = log.committed_s.to_numpy()
    payload = log.payload_bytes.to_numpy()
    if np.any(committed < registered):
        raise ValueError("A checkpoint was committed before its request.")
    def cumulative(clock, stamp):
        return np.array([payload[stamp <= instant].sum() / 1e9 for instant in clock])
    request = cumulative(edges, registered)
    saved = cumulative(edges, committed)
    inventory = np.array([payload[(registered <= t) & (committed > t)].sum() / 1e9 for t in edges])
    delta = np.diff(request) - np.diff(saved)
    discrepancy = np.max(abs(delta - np.diff(inventory)))
    if discrepancy > 1e-7:
        raise ArithmeticError("Pending-byte balance fails at a bin boundary.")
    return pd.DataFrame(dict(bin=np.arange(1, number + 1), elapsed_min=(edges[1:] - start) / 60.,
                             write_GB=np.diff(request), durable_GB=np.diff(saved),
                             opening_GB=inventory[:-1], pending_GB=inventory[1:],
                             closure_GB=delta - np.diff(inventory)))


if __name__ == "__main__":
    checkpoint_window("M4", 168, 24, 75.).to_csv(OUT / "checkpoint_window_1400.csv", index=False)

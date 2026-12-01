"""Evaluate the integer master's three-port recovery constraints after each retiming."""
from functools import lru_cache

import numpy as np
import pandas as pd

from recovery import H, kernel


@lru_cache(maxsize=1)
def predecessor_limits():
    healthy_capacity = np.arange(4, 11)
    recoverable = np.array([kernel(int(n))[0, 8, 4, 0] for n in healthy_capacity])
    intercept = np.min(recoverable - H * healthy_capacity)
    return recoverable[-1], 0.5 * H * 47 + intercept


def margins(total_seats, pending, inference):
    terminal_limit, shared_limit = predecessor_limits()
    healthy_seats = total_seats.sum(axis=1, keepdims=True) - total_seats
    own_claim = 0.25 * (total_seats - inference + pending) + inference
    return (24 - total_seats, 40 - healthy_seats, terminal_limit - own_claim,
            shared_limit - own_claim - 0.5 * H * healthy_seats)


def admissible(total_seats, pending, inference):
    return all(np.min(slack) >= -1e-9 for slack in margins(total_seats, pending, inference))


def audit(state, inference):
    slots, ports = np.indices(inference.shape)
    names = ("port_seats", "healthy_seats", "own_predecessor", "shared_predecessor")
    slacks = margins(state["seats"], state["pending"], inference)
    rows = pd.DataFrame({"slot": slots.ravel(), "port": ports.ravel() + 1})
    for name, slack in zip(names, slacks):
        rows[name] = slack.ravel()
    rows["accepted"] = rows[list(names)].min(axis=1) >= -1e-9
    return rows

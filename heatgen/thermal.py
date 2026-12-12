"""Rack heat and lumped thermal zone (same model and constants as 25_thermal.py)."""
import numpy as np

CTH, SETPOINT, LIMIT = 1.0, 24.0, 27.0
KP, KI = 2.0, 0.05
RACK = 20


def simulate(q_it, capacity, warm=120):
    q = np.r_[np.repeat(q_it[:1], warm), q_it]
    T, integ = SETPOINT, q[0] / KI
    out = np.empty(len(q))
    for t, h in enumerate(q):
        err = T - SETPOINT
        u = KP * err + KI * integ
        cool = min(max(u, 0.0), capacity)
        if 0.0 < u < capacity or (u >= capacity and err < 0) or (u <= 0 and err > 0):
            integ += err
        T += (h - cool) / CTH
        out[t] = T
    return out[warm:]


def rack_heat(cpu, mean_cpu, idle=0.4):
    return (idle * mean_cpu[:, None] + (1 - idle) * cpu).sum(0)

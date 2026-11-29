"""Calibrating and checking a chip file's per-event energies against measurements (the white paper's V8-V10 method).

A measurement is one workload run on the chip: per-step event counts (synaptic events, neuron updates, spikes
generated, messages sent), the cores it used and the measured dynamic energy per step. The model is

    E_step = s x (n_syn e_synop + n_upd e_neuron_update + n_gen e_spike_gen + n_msg e_spike_out) + k x cores

with the chip file's per-event energies e_*, a scale s and an optional per-core-step cost k. `fit` finds s (and k) by
least squares on log energy, every workload weighted equally; `holdout` fits on all workloads but one and predicts the
one left out, for each workload in turn. A new chip file whose values come from measurements should report the
held-out errors (the white paper's criterion: within a factor 2), not only the fit.

    from spikebill import calibrate
    pts = [calibrate.Measurement("pilotnet", dict(syn=2.29e6, upd=3.6e5, gen=3.3e4, msg=3.2e4), cores=74,
                                 dyn_J_per_step=6.8e-5), ...]
    rows = calibrate.holdout("loihi1", pts)
"""
from dataclasses import dataclass, field

import numpy as np

KEYS = ("syn", "upd", "gen", "msg")
PARAM = dict(syn="e_synop", upd="e_neuron_update", gen="e_spike_gen", msg="e_spike_out")


@dataclass
class Measurement:
    workload: str                 # points with the same workload form one fold of `holdout`
    counts: dict                  # per step: syn, upd, gen, msg (missing keys count as 0)
    cores: float
    dyn_J_per_step: float
    note: str = field(default="")


def _proxy(chip, m):
    return sum(float(m.counts.get(q, 0.0)) * chip[PARAM[q]] for q in KEYS)


def _load(chip):
    from . import chip as chip_mod
    return chip if isinstance(chip, chip_mod.Chip) else chip_mod.load(chip)


def predict(chip, m, s, k=0.0):
    """Predicted dynamic energy per step (J) of measurement m with scale s and per-core-step cost k."""
    return s * _proxy(_load(chip), m) + k * m.cores


def fit(chip, measurements, per_core=True):
    """(s, k) minimising the squared log error, each workload weighted equally. per_core=False fixes k = 0."""
    from scipy.optimize import least_squares
    c = _load(chip)
    ms = list(measurements)
    if not ms:
        raise ValueError("no measurements")
    if any(m.dyn_J_per_step <= 0 for m in ms):
        raise ValueError("measured dynamic energy must be > 0")
    n = {}
    for m in ms:
        n[m.workload] = n.get(m.workload, 0) + 1
    w = np.sqrt([1.0 / n[m.workload] for m in ms])
    px = np.array([_proxy(c, m) for m in ms]); cores = np.array([m.cores for m in ms], float)
    y = np.array([m.dyn_J_per_step for m in ms])

    def res(p):
        s, k = np.exp(p[0]), (p[1] if per_core else 0.0)
        return w * np.log(np.maximum(s * px + k * cores, 1e-300) / y)
    ub_k = float(y.max() / max(cores.min(), 1.0)) if per_core else 1e-300
    r = least_squares(res, [0.0, 0.0], bounds=([np.log(1e-4), 0.0], [np.log(1e4), max(ub_k, 1e-300)]))
    return float(np.exp(r.x[0])), (float(r.x[1]) if per_core else 0.0)


def holdout(chip, measurements, per_core=True, factor=2.0):
    """Leave-one-workload-out: for each workload, fit on the others and predict its points. Returns one row per
    workload: dict(workload, s, k, pred_over_measured (list), within (bool: every point within `factor`))."""
    ms = list(measurements)
    names = list(dict.fromkeys(m.workload for m in ms))
    if len(names) < 2:
        raise ValueError("holdout needs measurements from at least two workloads")
    rows = []
    for held in names:
        train = [m for m in ms if m.workload != held]
        s, k = fit(chip, train, per_core=per_core and len(train) >= 2)   # two parameters need two points
        r = [predict(chip, m, s, k) / m.dyn_J_per_step for m in ms if m.workload == held]
        rows.append(dict(workload=held, s=s, k=k, pred_over_measured=r,
                         within=all(1.0 / factor <= x <= factor for x in r)))
    return rows

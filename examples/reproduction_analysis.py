"""Why two published trends differ, and when gradient replay can be trusted.

* ``yang``: feasibility of the max-min combiner started from one point against its usual many
  starts, next to the values read from Yang et al. (2020), Fig. 5;
* ``zhu``: accuracy against the scheduling radius (Zhu et al. 2020, Fig. 7(b)) when devices send
  updates or whole models, with the stated noise and with noise that is not averaged over devices;
* ``replay``: aggregation error of replayed gradient-bank rounds against complete retraining with
  identical channels, noise, attackers and groups.

    AIRCOMPKIT_DATA=/path/to/data python examples/reproduction_analysis.py --part yang zhu replay
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import aircompkit as ac
from aircompkit.defense.evaluate import replay_defended
from aircompkit.learning import FederatedConfig, GradientBank, train
from aircompkit.learning.data import mnist
from aircompkit.receiver import MaxMinCombiner, zf_mse
from aircompkit.reproduce import yang2020, zhu2020

_DATA = None


def _init(root):
    global _DATA
    _DATA = mnist(root=root)


# ------------------------------------------------------------------- Yang et al.
def ascent_from_one_start(h, iters=400, step=0.5, temp=(1.0, 0.005)):
    """The ascent of ``MaxMinCombiner`` from a single start, the dominant eigenvector."""
    R = np.einsum("tkn,tkm->tnm", h, h.conj())
    m = np.linalg.eigh(R)[1][..., -1]
    lr = step / np.max(np.sum(np.abs(h) ** 2, axis=2), axis=1)[:, None]
    best, best_val = m, np.zeros(len(h))
    for tau in np.geomspace(*temp, iters):
        c = np.einsum("tkn,tn->tk", h, m.conj())
        G = np.abs(c) ** 2
        g = G.min(axis=1)
        best = np.where((g > best_val)[:, None], m, best)
        best_val = np.maximum(g, best_val)
        w = np.exp(-(G - g[:, None]) / (tau * np.maximum(g, 1e-300)[:, None]))
        w /= w.sum(axis=1, keepdims=True)
        m = m + lr * np.einsum("tk,tkn->tn", w * c.conj(), h)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
    return best


def yang(n_rx, trials, seed=0):
    K = yang2020.K
    g = np.random.default_rng([seed, n_rx])
    h = (g.standard_normal((trials, K, n_rx)) + 1j * g.standard_normal((trials, K, n_rx))) / 2**0.5
    p = np.ones(K)
    q = {"many_starts": zf_mse(h, MaxMinCombiner()(h, p, 1.0), p, 1.0),
         "one_start": zf_mse(h, ascent_from_one_start(h), p, 1.0)}
    return {k: {f"{x:g}": float(np.mean(10 * np.log10(v) <= x)) for x in yang2020.FIG5_GAMMA_DB}
            for k, v in q.items()}


# ------------------------------------------------------------------- Zhu et al.
ZHU = {"ideal": {}, "update_stated": {"transmit": "update"}, "model_stated": {"transmit": "model"},
       "model_stated_g0.01": {"transmit": "model", "g": 0.01},
       "update_unaveraged": {"transmit": "update", "unaveraged": True},
       "update_unaveraged_g0.01": {"transmit": "update", "unaveraged": True, "g": 0.01},
       "model_unaveraged": {"transmit": "model", "unaveraged": True},
       "model_unaveraged_g0.01": {"transmit": "model", "unaveraged": True, "g": 0.01}}


def zhu(case, ratio, split, seed, rounds):
    """``unaveraged``: receiver noise enters the average at the per-device receive SNR ``rho_0``
    instead of being divided by the number of scheduled devices."""
    c = ZHU[case]
    sc = zhu2020.scenario(c.get("g", 0.1), seed=seed)
    cfg = {"dataset": _DATA, "model": {"name": "mlp", "hidden": [64]}, "rounds": rounds,
           "partition": "iid" if split == "iid" else {"name": "shards", "shards_per_device": 2},
           "eval_every": max(rounds // 10, 1), "lr": 0.1, "batch_size": 50, "subchannels": zhu2020.M,
           "max_distance": ratio * zhu2020.R, "seed": seed, "transmit": c.get("transmit", "update")}
    if case == "ideal":
        cfg["aggregation"] = "ideal"
    if c.get("unaveraged"):
        dist = sc.devices.sample_distances(ac.SeedTree(seed).generator("devices"))
        sc.noise_var *= float(np.sum(dist <= ratio * zhu2020.R)) ** 2
    try:
        r = train(sc, FederatedConfig(**cfg))
    except ValueError:  # nobody inside the radius
        return None
    return {"acc": float(r["test_acc"][-1]), "n": int(r["n_scheduled"][0])}


# ------------------------------------------------------------------- replay
THREATS = {"clean": None, "sign_flip": {"attack": {"name": "sign_flip", "boost_db": 10}},
           "collude": {"attack": {"name": "collude", "boost_db": 10},
                       "knowledge": ["own_data", "own_csi", "honest_mean"]}}
DEFENSES = {"none": "none", "group_gm15": {"name": "group_gm", "groups": 15},
            "median": {"name": "digital_robust", "rule": "median"}, "genie": "genie"}


def _system(seed):
    return ac.Scenario(devices={"name": "fixed", "K": 30, "p_max": 1.0},
                       channel={"name": "rayleigh", "n_rx": 12}, receiver="maxmin",
                       power_control="channel_inversion", noise_var=10 ** -0.5,
                       symbols="complex", seed=1000 + seed)


def replay(attack, seed, rounds):
    """One bank from an attack-free run with exact aggregation, replayed against every defence,
    and one complete training run per defence with the same randomness."""
    cfg = {"dataset": _DATA, "partition": {"name": "dirichlet", "alpha": 0.5, "min_size": 64},
           "model": {"name": "mlp", "hidden": [64]}, "rounds": rounds, "eval_every": rounds // 20,
           "lr": 0.1, "batch_size": 64, "clip": 0.2, "seed": seed}
    at = list(range(0, rounds, max(rounds // 20, 1)))
    bank = GradientBank()
    ref = train(_system(seed), FederatedConfig(**cfg, aggregation="ideal", record_bank=at), bank=bank)
    threat = None if attack == "clean" else {**THREATS[attack], "n_attackers": 5, "seed": 100 + seed}
    out = {"rounds": at, "ideal_acc": ref["test_acc"].tolist()}
    for d, spec in DEFENSES.items():
        full = train(_system(seed), FederatedConfig(**cfg, threat=threat, defense=spec))
        rep = replay_defended(_system(seed), bank, threat, spec, clip=0.2, paired=True)
        out[d] = {"replay": rep["nmse"][:, 0].tolist(), "retrain": full["agg_nmse"][at].tolist(),
                  "acc": full["test_acc"].tolist()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="*", default=["yang", "zhu", "replay"])
    ap.add_argument("--data-root")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--trials", type=int, default=1000, help="channel draws per antenna count")
    ap.add_argument("--rounds", type=int, help="default: 100 (zhu), 200 (replay)")
    ap.add_argument("--out", default="results/reproduction_analysis")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if "yang" in a.part:
        jobs += [(yang, (int(n), a.trials)) for n in yang2020.FIG5_N]
    if "replay" in a.part:
        jobs += [(replay, (k, s, a.rounds or 200)) for s in range(a.seeds) for k in THREATS]
    if "zhu" in a.part:
        jobs += [(zhu, (c, q, sp, s, a.rounds or 100)) for s in range(a.seeds)
                 for sp in ("iid", "noniid") for q in zhu2020.FIG7_RATIOS for c in ZHU]
    name = lambda f, args: out / ("__".join([f.__name__, *map(str, args)]) + ".json")
    jobs = [j for j in jobs if not name(*j).exists()]
    print(f"{len(jobs)} jobs", flush=True)
    needs_data = any(p != "yang" for p in a.part)
    with ProcessPoolExecutor(a.workers, initializer=_init if needs_data else None,
                             initargs=(a.data_root,) if needs_data else ()) as ex:
        futs = {ex.submit(f, *args): name(f, args) for f, args in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            futs[fu].write_text(json.dumps(fu.result()))
            print(f"{i}/{len(jobs)} {futs[fu].stem}", flush=True)


if __name__ == "__main__":
    main()

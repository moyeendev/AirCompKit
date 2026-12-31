"""Monte Carlo on a gradient bank (FEATURES M3): stored honest updates, a fresh channel, fresh
attacker set and fresh noise per trial. ``detection_sweep`` scores a detector on one received
block; ``replay_defended`` replays stored rounds through an attack and a defence."""

from __future__ import annotations

from typing import Any

import numpy as np

from aircompkit.core.rng import SeedTree
from aircompkit.learning.array import Receiver, normalise, pack


def detection_sweep(scenario, updates: list[np.ndarray], attack: Any, n_attackers: int,
                    detector: Any, trials: int = 200, clip: float | None = None,
                    seed: int = 0) -> dict[str, float]:
    """Per-trial: pick a stored update matrix ``[K, d]``, draw ``n_attackers`` attackers, let
    them run ``attack`` on the array-level channel, run ``detector.detect(Y, A, noise_var)``.

    Returns ``tpr`` (detected attackers / attackers), ``fp`` (honest devices flagged per trial),
    ``cover`` (all attackers flagged) and ``exact`` (flagged set == attacker set).
    """
    from aircompkit.core.registry import build

    attack = build("attack", attack)
    tree = SeedTree(seed)
    rng = tree.generator("trials")
    dist = scenario.devices.sample_distances(SeedTree(scenario.seed).generator("devices"))
    p_max = scenario.devices.power_budgets()
    tp = fp = cover = exact = 0
    for t in range(trials):
        G = np.asarray(updates[rng.integers(len(updates))], float)
        K = G.shape[0]
        byz = np.sort(rng.choice(K, n_attackers, replace=False)) if n_attackers else np.zeros(0, int)
        hon = np.setdiff1d(np.arange(K), byz)
        x, _ = normalise(G, clip)
        gref = pack(G[hon].mean(axis=0))  # scale is irrelevant: attacks normalise it
        rx = Receiver(scenario, x, p_max, dist, tree.child("trial").child(str(t)),
                      attackers=byz, attack=attack if n_attackers else None, gref=gref)
        r = rx.transmit()
        flg = {int(k) for k in detector.detect(r.Y, r.A, r.noise_var)}
        B = set(byz.tolist())
        tp += len(flg & B)
        fp += len(flg - B)
        cover += int(flg >= B)
        exact += int(flg == B)
    return {"tpr": tp / max(n_attackers * trials, 1), "fp": fp / trials,
            "cover": cover / trials, "exact": exact / trials}


def replay_defended(scenario, bank, threat: Any, defense: Any, clip: float | None = None,
                    trials: int = 1, paired: bool = False, seed: int = 0) -> dict[str, np.ndarray]:
    """Send the stored rounds of a ``GradientBank`` through ``threat`` and ``defense``.

    ``paired=True`` (one trial) reuses exactly the channel, noise and grouping that ``train``
    draws for that round of ``scenario``, so a difference from the training run is due only to
    the stored updates having been computed on another trajectory. Returns, per stored round and
    trial, ``nmse [rounds, trials]`` against the honest mean, and ``rounds``. Replay evaluates one
    round at a time: it says nothing about how an aggregation error changes later rounds.
    """
    from aircompkit.adversary import as_threat
    from aircompkit.core.registry import build
    from aircompkit.learning.array import unpack

    threat = as_threat(threat)
    defense = build("defense", defense)
    phys = SeedTree(scenario.seed)
    dist = scenario.devices.sample_distances(phys.generator("devices"))
    p_max = scenario.devices.power_budgets()
    byz = threat.attackers(scenario.devices.K) if threat is not None else np.zeros(0, int)
    trials = 1 if paired else trials
    out = np.empty((len(bank), trials))
    for i, (t, ids, X) in enumerate(zip(bank.rounds, bank.device_ids, bank.updates)):
        X = np.asarray(X, float)
        bad = np.flatnonzero(np.isin(ids, byz))
        good = np.setdiff1d(np.arange(len(ids)), bad)
        ideal = X[good].mean(axis=0)
        x, nu = normalise(X, clip)
        for j in range(trials):
            node = (phys.child("round").child(str(t)) if paired
                    else SeedTree(seed).child(f"replay{i}").child(str(j)))
            defense.reset(len(ids))
            rx = Receiver(scenario, x, p_max, dist, node, attackers=bad,
                          attack=threat.attack if threat is not None else None, gref=pack(ideal),
                          jammer=threat.jammer if threat is not None else None, device_ids=ids)
            est, keff, _ = defense.aggregate(rx, {"attackers": bad})
            agg = nu * unpack(est, X.shape[1]) / keff
            out[i, j] = np.sum((agg - ideal) ** 2) / max(np.sum(ideal**2), 1e-300)
    return {"rounds": np.asarray(bank.rounds), "nmse": out}

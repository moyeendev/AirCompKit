"""Robustness study of over-the-air federated learning on MNIST, with paired seeds.

Same system as ``secure_otafl.py`` (K = 30, 12 antennas, max-min combiner, channel inversion,
5 dB SNR, Dirichlet(0.5)), extended in five parts:

* ``attacks``: all seven attacks, two of them in two variants, against six defences, 5 attackers;
* ``budget``:  every defence trained until it has spent the same number of channel uses;
* ``fraction``: 1 to 12 attackers of 30;
* ``groups``:  number of groups of the group geometric median against the number of attackers;
* ``csi``, ``detector``, ``noise``: channel-estimation error, imperfect detection, and accuracy
  against the receiver-noise privacy budget.

    AIRCOMPKIT_DATA=/path/to/data python examples/robustness_study.py --part attacks --workers 12
    python examples/robustness_study.py --summary

Each run is written to its own file in ``--out`` and skipped when it exists, so an interrupted
study continues where it stopped.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per process; the study is parallel over runs

import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

import aircompkit as ac
from aircompkit.core.registry import register
from aircompkit.learning import FederatedConfig, train
from aircompkit.learning.data import mnist

K, N, SNR_DB = 30, 12, 5.0
OMNI = ["own_data", "own_csi", "honest_mean"]
ATTACKS: dict[str, dict[str, Any]] = {
    "gaussian": {"attack": {"name": "gaussian", "boost_db": 10}},
    "sign_flip": {"attack": {"name": "sign_flip", "boost_db": 10}},
    "scaled": {"attack": {"name": "scaled", "boost_db": 10}},
    "collude": {"attack": {"name": "collude", "boost_db": 10}, "knowledge": OMNI},
    "misalign": {"attack": {"name": "misalign", "boost_db": 10}},
    "label_flip": {"attack": {"name": "label_flip", "boost_db": 10}},
    "label_flip_7to1": {"attack": {"name": "label_flip", "boost_db": 10, "source": 7, "target": 1}},
    "csi_spoof": {"attack": {"name": "csi_spoof", "factor": 0.1}},
    "csi_spoof_rev": {"attack": {"name": "csi_spoof", "factor": 0.1, "reverse": True}},
}
DEFENSES: dict[str, Any] = {
    "none": "none",
    "group_gm6": {"name": "group_gm", "groups": 6},
    "group_gm15": {"name": "group_gm", "groups": 15},
    "median": {"name": "digital_robust", "rule": "median"},
    "outlier": "outlier_filter",
    "genie": "genie",
}
USES = {"none": 1, "group_gm6": 6, "group_gm15": 15, "median": 30, "outlier": 30, "genie": 1}
MAIN = ("sign_flip", "collude")


def jobs(part: str, seeds: int) -> list[dict[str, Any]]:
    """Every run of a part as a flat dict; equal runs in different parts share one file."""
    out = []

    def add(attack, defense, seed, n=5, rounds=200, **kw):
        out.append({"attack": attack, "defense": defense, "n": n, "seed": seed, "rounds": rounds, **kw})

    for s in range(seeds):
        if part == "attacks":
            add("none", "ideal", s, n=0)
            for d in DEFENSES:
                add("none", d, s, n=0)
                for a in ATTACKS:
                    add(a, d, s)
        elif part == "budget":  # 1200 channel uses each
            for a in MAIN:
                for d in DEFENSES:
                    add(a, d, s, rounds=1200 // USES[d])
        elif part == "fraction":
            for a in (*MAIN, "label_flip"):
                for d in DEFENSES:
                    for n in (1, 3, 5, 7, 9, 12):
                        add(a, d, s, n=n)
        elif part == "groups":
            for a in MAIN:
                for g in (3, 6, 10, 15, 30):
                    for n in (1, 3, 5, 7):
                        add(a, f"group_gm{g}", s, n=n)
        elif part == "csi":
            for a in MAIN:
                for d in DEFENSES:
                    for e in (0.01, 0.05, 0.1, 0.2):
                        add(a, d, s, csi=e)
        elif part == "detector":
            for a in MAIN:
                for miss in (0.05, 0.1, 0.2, 0.5):
                    add(a, "genie", s, miss=miss)
                for fa in (0.02, 0.05, 0.1, 0.2):
                    add(a, "genie", s, fa=fa)
            add("none", "genie", s, n=0, fa=0.2)  # cost of the nulls alone
        elif part == "noise":
            for snr in (5, -5, -15, -25, -35, -45, -55, -65):
                add("none", "none", s, n=0, snr=snr)
        else:
            raise ValueError(part)
    return out


def key(j: dict[str, Any]) -> str:
    return "__".join(f"{k}={j[k]}" for k in sorted(j)).replace("/", "-")


_DATA = None


@register("receiver", "maxmin_cached")
class CachedCombiner:
    """Reuses combiners designed for identical estimated channels. Paired runs (same seed, other
    attack or attacker count) see the same channels, so this changes the run time only."""

    def __init__(self) -> None:
        self.inner = ac.build("receiver", "maxmin")
        self.memo: dict[bytes, np.ndarray] = {}

    def __call__(self, h, p_max, noise_var):
        k = hashlib.blake2b(h.tobytes() + np.asarray(p_max).tobytes(), digest_size=16).digest()
        if k not in self.memo:
            self.memo[k] = self.inner(h, p_max, noise_var)
        return self.memo[k]


def _init(root: str | None) -> None:
    global _DATA
    _DATA = mnist(root=root)


def chunks(items: list[dict[str, Any]], size: int = 10) -> list[list[dict[str, Any]]]:
    """Runs that share their channels, together; low seeds first."""
    fam = defaultdict(list)
    for j in items:
        d = "single" if j["defense"] in ("none", "genie") else j["defense"]
        fam[(j["seed"], d, j.get("csi", 0.0), j["rounds"])].append(j)
    out = [v[i: i + size] for v in fam.values() for i in range(0, len(v), size)]
    return sorted(out, key=lambda c: c[0]["seed"])


def run_chunk(js: list[dict[str, Any]], out: str) -> int:
    comb = CachedCombiner()
    for j in js:
        run_one(j, out, comb)
    return len(js)


def run_one(j: dict[str, Any], out: str, combiner: Any = "maxmin") -> str:
    path = Path(out) / f"{key(j)}.json"
    if path.exists():
        return path.name
    s, d = j["seed"], j["defense"]
    snr = j.get("snr", SNR_DB)
    kw: dict[str, Any] = {}
    if d == "ideal":
        kw["aggregation"] = "ideal"
    else:
        spec = DEFENSES.get(d, {"name": "group_gm", "groups": int(d.removeprefix("group_gm"))}
                            if d.startswith("group_gm") else d)
        if "miss" in j or "fa" in j:
            spec = {"name": "genie", "miss": j.get("miss", 0.0), "false_alarm": j.get("fa", 0.0)}
        kw["defense"] = spec
    if j["n"]:
        kw["threat"] = {**ATTACKS[j["attack"]], "n_attackers": j["n"], "seed": 100 + s}
    sc = ac.Scenario(devices={"name": "fixed", "K": K, "p_max": 1.0},
                     channel={"name": "rayleigh", "n_rx": N}, receiver="maxmin",
                     power_control="channel_inversion", noise_var=10 ** (-snr / 10),
                     impairments={"csi_error": j.get("csi", 0.0)}, symbols="complex", seed=1000 + s)
    cfg = FederatedConfig(dataset=_DATA, partition={"name": "dirichlet", "alpha": 0.5, "min_size": 64},
                          model={"name": "mlp", "hidden": [64]}, rounds=j["rounds"],
                          eval_every=max(j["rounds"] // 20, 1), lr=0.1, batch_size=64, clip=0.2,
                          seed=s, **kw)
    t0 = time.time()
    sc.receiver = combiner if callable(combiner) else sc.receiver
    r = train(sc, cfg)
    rec = {**j, "elapsed_s": time.time() - t0, "eval_round": r["eval_round"].tolist(),
           "test_acc": r["test_acc"].tolist(), "channel_uses": float(r["channel_uses"].mean()),
           "agg_nmse": float(np.median(r["agg_nmse"]))}
    if "asr" in r.arrays:
        rec["asr"] = r["asr"].tolist()
    if "det_tp" in r.arrays and j["n"]:
        rec["tpr"] = float(r["det_tp"].mean() / j["n"])
    if "det_fp" in r.arrays:
        rec["fpr"] = float(r["det_fp"].mean() / (K - j["n"]))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(path)
    return path.name


def load(out: str | Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(Path(out).glob("*.json"))]


def final(rec: dict[str, Any], field: str = "test_acc") -> float:
    """Mean of the last three evaluations, in percent."""
    return 100 * float(np.mean(rec[field][-3:]))


def summarise(recs: list[dict[str, Any]], *by: str, field: str = "test_acc") -> dict[tuple, tuple]:
    """``(mean, 95 % t half-width, runs)`` over seeds, grouped by the job fields ``by``."""
    from math import sqrt
    t95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}
    groups = defaultdict(list)
    for r in recs:
        groups[tuple(r.get(b) for b in by)].append(
            final(r, field) if isinstance(r.get(field), list) else 100 * r[field])
    return {k: (float(np.mean(v)), t95.get(len(v), 2.0) * float(np.std(v, ddof=1)) / sqrt(len(v))
                if len(v) > 1 else float("nan"), len(v)) for k, v in groups.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="*", default=["attacks", "budget", "fraction", "groups", "csi",
                                                   "detector", "noise"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 4, 1))
    ap.add_argument("--data-root")
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--limit", type=int, help="run only the first LIMIT jobs (smoke test)")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if not a.summary:
        todo = {key(j): j for p in a.part for j in jobs(p, a.seeds)}
        todo = {k: j for k, j in todo.items() if not (Path(a.out) / f"{k}.json").exists()}
        items = list(todo.values())[: a.limit]
        print(f"{len(items)} runs on {a.workers} workers", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.data_root,)) as ex:
            futs = [ex.submit(run_chunk, c, a.out) for c in chunks(items)]
            done = 0
            for f in as_completed(futs):
                done += f.result()
                print(f"{done}/{len(items)}  {time.time() - t0:.0f} s", flush=True)
    recs = load(a.out)
    for k, (m, h, n) in sorted(summarise([r for r in recs if len(r) and r["rounds"] == 200],
                                         "attack", "defense", "n", "csi", "miss", "fa", "snr").items(),
                               key=str):
        print(f"{k}: {m:.1f} +/- {h:.1f} ({n})")


if __name__ == "__main__":
    main()

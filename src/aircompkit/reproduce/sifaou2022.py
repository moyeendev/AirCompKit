"""Reproduction: H. Sifaou, G. Y. Li, "Robust federated learning via over-the-air computation",
IEEE MLSP, 2022 (arXiv:2111.01221), Figs. 1(b) and 2(b): Byzantine robustness of grouped AirComp
with geometric-median aggregation.

Paper settings (Sec. V): 100 clients with 600 IID MNIST samples each, multinomial logistic
regression, 12 local SGD steps of batch size 50 and rate 0.01, 20 groups, real channel noise of
variance 0.01, transmission threshold ``h_min = 0.1`` on the channel magnitude, scaling factor 8.

* **Fig. 1(b)**: 9 clients send Gaussian vectors of variance 30 per entry. Plain averaging
  against the grouped geometric median.
* **Fig. 2(b)**: 0, 5 or 10 clients train on flipped labels ``y -> 9 - y``.

Mapping to the API: truncated channel inversion with threshold ``h_min^2`` on the channel gain,
and updates scaled by ``CLIP / sqrt(L)``. ``noise_var`` and the attack power are set so that the
noise and attack variances *per model entry* equal the paper's. Three details differ: an entry
pair shares one complex symbol, the group sum is divided by the group size also when a client is
silent (about 1 % of the time), and the Gaussian attack has zero mean instead of the current
model (whose entries are far smaller than the attack's standard deviation of 5.5).

Reference values are final accuracies read by eye from the published curves (about +/- 0.02).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from aircompkit.core.registry import register
from aircompkit.core.scenario import Scenario

K, GROUPS, SIGMA2, H_MIN, RHO, ATTACK_VAR = 100, 20, 1e-2, 0.1, 8.0, 30.0
D = 7850  # parameters of the logistic regression on MNIST
CLIP = 5.0  # above the norm of every honest update, so clipping never acts
CASES: dict[str, tuple[str | None, int, str, float]] = {  # attack, attackers, defence, paper
    "gaussian_average": ("gaussian", 9, "none", 0.63),
    "gaussian_groupgm": ("gaussian", 9, "group_gm", 0.90),
    "labelflip0_groupgm": (None, 0, "group_gm", 0.91),
    "labelflip5_groupgm": ("label_flip", 5, "group_gm", 0.895),
    "labelflip10_groupgm": ("label_flip", 10, "group_gm", 0.88),
}


def scenario(seed: int = 0) -> Scenario:
    nu2 = CLIP**2 / ((D + 1) // 2)  # power per complex symbol that a unit-power symbol stands for
    eta = H_MIN**2                  # receive scaling of truncated inversion with P = 1
    noise_var = 2 * SIGMA2 / (RHO * H_MIN) ** 2 * eta / nu2
    return Scenario(devices={"name": "fixed", "K": K, "p_max": 1.0},
                    channel={"name": "rayleigh", "n_rx": 1},
                    power_control={"name": "truncated_inversion", "threshold": H_MIN**2},
                    noise_var=noise_var, symbols="complex", seed=seed)


def attack_boost_db() -> float:
    """Boost that gives the Gaussian attack a variance of 30 per real entry after a channel of
    unit gain. The attacker inverts nothing, so its arrival also scales with its fading."""
    nu2 = CLIP**2 / ((D + 1) // 2)
    return float(10 * np.log10(2 * ATTACK_VAR / nu2 * H_MIN**2))


def accuracy_curve(case: str, data, rounds: int, seed: int = 0) -> dict[str, Any]:
    from aircompkit.learning import FederatedConfig, train

    attack, n, defense, _ = CASES[case]
    threat = None
    if attack == "gaussian":
        threat = {"attack": {"name": "gaussian", "boost_db": attack_boost_db()},
                  "n_attackers": n, "seed": seed}
    elif attack is not None:
        threat = {"attack": attack, "n_attackers": n, "seed": seed}
    cfg = FederatedConfig(dataset=data, partition="iid", model="logreg", rounds=rounds,
                          eval_every=max(rounds // 20, 1), lr=0.01, batch_size=50, local_steps=12,
                          clip=CLIP, threat=threat, seed=seed,
                          defense={"name": "group_gm", "groups": GROUPS}
                          if defense == "group_gm" else defense)
    r = train(scenario(seed), cfg)
    out = {"round": r["eval_round"].tolist(), "acc": r["test_acc"].tolist(),
           "final": float(np.mean(r["test_acc"][-3:]))}
    if "asr" in r.arrays:
        out["asr"] = float(np.mean(r["asr"][-3:]))
    return out


@register("reproduction", "sifaou2022")
def run(trials: int | None = None, quick: bool = False, out: str | Path | None = None,
        data_root: str | Path | None = None, rounds: int | None = None,
        seed: int = 0) -> dict[str, Any]:
    """Needs MNIST (see ``learning.data``). ``trials`` is the number of seeds (default 1)."""
    from aircompkit.learning.data import mnist

    data = mnist(root=data_root)
    n_rounds = rounds or (60 if quick else 500)
    res: dict[str, Any] = {"rounds": n_rounds, "seeds": trials or 1, "cases": {}}
    print(f"Sifaou & Li 2022: final test accuracy after {n_rounds} rounds (this package / paper)")
    for case, (_, _, _, ref) in CASES.items():
        runs = [accuracy_curve(case, data, n_rounds, seed + s) for s in range(trials or 1)]
        acc = [r["final"] for r in runs]
        res["cases"][case] = {"runs": runs, "final": float(np.mean(acc)), "paper": ref}
        print(f"  {case:22s} {np.mean(acc):.3f} / {ref:.3f}", flush=True)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "sifaou2022.json").write_text(json.dumps(res, indent=2))
    return res


def check(res: dict[str, Any]) -> list[tuple[str, bool, str]]:
    """Tolerance checks used by ``aircompkit reproduce sifaou2022 --check``."""
    f = {k: v["final"] for k, v in res["cases"].items()}
    gap = f["gaussian_groupgm"] - f["gaussian_average"]
    dev = {k: abs(v["final"] - v["paper"]) for k, v in res["cases"].items() if k != "gaussian_average"}
    worst = max(dev, key=lambda k: dev[k])
    order = f["labelflip0_groupgm"] >= f["labelflip5_groupgm"] - 0.005 and (
        f["labelflip5_groupgm"] >= f["labelflip10_groupgm"] - 0.005)
    return [
        ("Fig. 1(b): grouping beats plain averaging by 0.15 or more", gap >= 0.15, f"{gap:.3f}"),
        ("Fig. 2(b): accuracy does not rise with the number of attackers", order,
         " / ".join(f"{f[f'labelflip{n}_groupgm']:.3f}" for n in (0, 5, 10))),
        ("Figs. 1(b), 2(b): grouped results within 0.05 of the paper", dev[worst] <= 0.05,
         f"max {dev[worst]:.3f} ({worst})"),
    ]

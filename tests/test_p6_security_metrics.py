"""Attack success rate, detector, imperfect detection, CSI errors on the digital path, paired
replay and round timing."""

import numpy as np
import pytest

import aircompkit as ac
from aircompkit.adversary import LabelFlip
from aircompkit.core.rng import SeedTree
from aircompkit.defense import Genie, OutlierFilter
from aircompkit.defense.evaluate import replay_defended
from aircompkit.learning import FederatedConfig, GradientBank, synthetic, train
from aircompkit.learning.array import Receiver
from aircompkit.metrics.timing import round_time


def scen(K=12, **kw):
    base = {"devices": {"name": "fixed", "K": K, "p_max": 1.0},
            "channel": {"name": "rayleigh", "n_rx": 8},
            "receiver": {"name": "maxmin", "iters": 60, "random_inits": 2},
            "power_control": "channel_inversion", "noise_var": 0.01, "symbols": "complex", "seed": 3}
    base.update(kw)
    return ac.Scenario(**base)


def rcv(sc, attackers=(), attack=None, L=400):
    rng = np.random.default_rng(0)
    K = sc.devices.K
    x = (rng.standard_normal((K, L)) + 1j * rng.standard_normal((K, L))) / np.sqrt(2)
    return Receiver(sc, x, sc.devices.power_budgets(), None, SeedTree(0).child("r"),
                    attackers=np.asarray(attackers, int),
                    attack=ac.build("attack", attack) if attack else None, gref=x.mean(axis=0)), x


def test_label_flip_modes():
    y = np.arange(10)
    np.testing.assert_array_equal(LabelFlip().flip_labels(y, 10), 9 - y)
    z = LabelFlip(source=7, target=1).flip_labels(y, 10)
    assert z[7] == 1 and np.sum(z != y) == 1
    with pytest.raises(ValueError):
        LabelFlip(source=7)


def test_attack_success_rate_grows_with_attackers():
    data = synthetic(n_train=2000, n_test=800, seed=1)
    cfg = {"dataset": data, "rounds": 40, "eval_every": 40, "clip": 1.0, "model": "logreg"}
    asr = [train(scen(), FederatedConfig(**cfg, threat={"attack": "label_flip", "n_attackers": n}))
           ["asr"][-1] for n in (0, 9)]
    assert 0 <= asr[0] < asr[1] <= 1
    assert "asr" not in train(scen(), FederatedConfig(**cfg)).arrays


def test_orthogonal_access_sees_csi_error_and_spoofing():
    clean, x = rcv(scen(noise_var=0.0))
    np.testing.assert_allclose(clean.transmit_orthogonal(), x, atol=1e-12)
    noisy, x = rcv(scen(noise_var=0.0, impairments={"csi_error": 0.1}))
    assert np.linalg.norm(noisy.transmit_orthogonal() - x) > 0.1
    spoof, x = rcv(scen(noise_var=0.0), [2], {"name": "csi_spoof", "factor": 0.1})
    est = spoof.transmit_orthogonal()
    np.testing.assert_allclose(est[2], 10 * x[2], atol=1e-9)
    np.testing.assert_allclose(est[3], x[3], atol=1e-12)
    rev, _ = rcv(scen(noise_var=0.0), [2], {"name": "csi_spoof", "factor": 0.1, "reverse": True})
    np.testing.assert_allclose(rev.transmit_orthogonal()[2], -10 * x[2], atol=1e-9)


def test_outlier_filter_flags_boosted_attackers():
    rx, _ = rcv(scen(), [1, 4], {"name": "sign_flip", "boost_db": 10})
    _, _, flagged = OutlierFilter().aggregate(rx, {})
    assert {1, 4} <= flagged and len(flagged) <= 4


def test_imperfect_genie_error_rates():
    sc = scen()
    ctx = {"attackers": np.array([0, 5])}
    rx, _ = rcv(sc, [0, 5], "sign_flip")
    assert Genie().aggregate(rx, ctx)[2] == {0, 5}
    assert Genie(miss=1.0).aggregate(rx, ctx)[2] == set()
    assert len(Genie(false_alarm=1.0).aggregate(rx, ctx)[2]) == 7  # N - 1
    kept = []
    for i in range(60):
        rx.node = SeedTree(i).child("r")
        kept.append(Genie(false_alarm=1.0).aggregate(rx, ctx)[2])
    share = [np.mean([k in f for f in kept]) for k in range(len(rx.x))]
    assert max(share) - min(share) < 0.5  # surplus flags are dropped without favouring any device
    est, keff, flagged = Genie().aggregate(rx, {"attackers": np.arange(9)})  # more than N - 1
    assert len(flagged) == 7 and np.isfinite(keff) and np.all(np.isfinite(est))
    with pytest.raises(ValueError):
        Genie(miss=1.5)


@pytest.mark.parametrize("defense", ["none", {"name": "group_gm", "groups": 4}, "outlier_filter"])
def test_paired_replay_on_own_trajectory_equals_training(defense):
    data = synthetic(n_train=1000, n_test=200, seed=1)
    threat = {"attack": {"name": "sign_flip", "boost_db": 6}, "n_attackers": 2}
    bank = GradientBank()
    cfg = FederatedConfig(dataset=data, rounds=6, eval_every=6, clip=1.0, threat=threat,
                          defense=defense, record_bank=[0, 3, 5])
    res = train(scen(), cfg, bank=bank)
    rep = replay_defended(scen(), bank, threat, defense, clip=1.0, paired=True)
    np.testing.assert_allclose(rep["nmse"][:, 0], res["agg_nmse"][[0, 3, 5]], rtol=1e-3)


def test_round_time():
    a, b = round_time(1001, 1), round_time(1001, 30)
    assert b["uplink"] == pytest.approx(30 * a["uplink"]) and a["uplink"] == pytest.approx(501e-7)
    assert a["total"] == pytest.approx(a["train"] + a["communication"])
    with pytest.raises(ValueError):
        round_time(10, -1)

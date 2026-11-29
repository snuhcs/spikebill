import pytest

from spikebill import calibrate


def _pts(s=0.6, k=4e-9, noise=(1.0, 1.0, 1.0, 1.0)):
    c = calibrate._load("loihi1")
    raw = [("a", dict(syn=2e6, upd=3e5, gen=3e4, msg=3e4), 74), ("b", dict(syn=1e5, upd=784, gen=130, msg=130), 33),
           ("b", dict(syn=5e5, upd=784, gen=700, msg=700), 33), ("c", dict(syn=1e4, upd=1000, gen=100, msg=100), 7)]
    out = []
    for (wl, cnt, cores), f in zip(raw, noise):
        m = calibrate.Measurement(wl, cnt, cores, 1.0)
        m.dyn_J_per_step = f * calibrate.predict(c, m, s, k)
        out.append(m)
    return out


def test_fit_recovers_scale_and_core_cost():
    s, k = calibrate.fit("loihi1", _pts())
    assert s == pytest.approx(0.6, rel=1e-3) and k == pytest.approx(4e-9, rel=1e-2)
    s1, k1 = calibrate.fit("loihi1", _pts(k=0.0), per_core=False)
    assert s1 == pytest.approx(0.6, rel=1e-6) and k1 == 0.0


def test_holdout_flags_the_outlier():
    rows = {r["workload"]: r for r in calibrate.holdout("loihi1", _pts(noise=(1, 1, 1, 13.0)))}
    assert not rows["c"]["within"] and rows["c"]["pred_over_measured"][0] < 0.5     # predicted far too low
    clean = calibrate.holdout("loihi1", _pts())
    assert all(r["within"] for r in clean)
    with pytest.raises(ValueError):
        calibrate.holdout("loihi1", _pts()[:1])

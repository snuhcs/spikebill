import pytest

from spikebill import chip as chip_mod


def test_same_size_is_identity_in_values():
    c = chip_mod.load("loihi2")
    n = c.with_topology(c.tiles_x, c.tiles_y)
    assert n.cores_per_chip == c.cores_per_chip
    for k in c.params:
        assert n[k] == pytest.approx(c[k])


def test_static_scales_with_cores_and_fixed_part():
    c = chip_mod.load("loihi2")
    big = c.with_topology(16, 8)                       # 4x the cores
    assert big.cores_per_chip == 4 * c.cores_per_chip
    assert big["p_static_chip"] == pytest.approx(4 * c["p_static_chip"])
    assert big.at("high")["p_static_chip"] == pytest.approx(4 * c.at("high")["p_static_chip"])
    half = c.with_topology(16, 8, static_fixed=0.5)
    assert half["p_static_chip"] == pytest.approx(c["p_static_chip"] * (0.5 + 0.5 * 4))
    assert big["e_hop"] == c["e_hop"] and big["t_barrier_multichip"] == c["t_barrier_multichip"]


def test_barrier_rule():
    c = chip_mod.load("loihi2")                        # 8x4 tiles: diameter 10
    assert c.with_topology(16, 8)["t_barrier"] == c["t_barrier"]
    assert c.with_topology(16, 8, barrier="diameter")["t_barrier"] == pytest.approx(c["t_barrier"] * 22 / 10)


def test_bad_args():
    c = chip_mod.load("loihi2")
    with pytest.raises(ValueError):
        c.with_topology(0, 4)
    with pytest.raises(ValueError):
        c.with_topology(8, 4, static_fixed=1.5)
    with pytest.raises(ValueError):
        c.with_topology(8, 4, barrier="log")

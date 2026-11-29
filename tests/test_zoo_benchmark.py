import json

import pytest

from spikebill import chip, cli, zoo


def test_reference_chip_scores_one():
    rows = zoo.benchmark("loihi2", models=["spikingformer_8_512"], workers=4)
    (r,) = rows
    ref = zoo.reference("spikingformer_8_512")["value"]
    assert r["energy_J"] == pytest.approx(ref["energy_J"], rel=1e-9)
    assert r["energy_vs_ref"] == pytest.approx(1.0) and r["latency_vs_ref"] == pytest.approx(1.0)
    assert r["edp_vs_ref"] == pytest.approx(1.0)


def test_scaled_energy_chip_and_table():
    c = chip.load("loihi2")
    for k in ("e_synop", "e_neuron_update", "e_neuron_active", "e_spike_gen", "e_spike_out", "e_hop", "e_chip_hop",
              "p_static_core", "p_static_chip"):
        if k in c.params:
            c.params[k] = dict(c.params[k], **{e: 2 * c.params[k][e] for e in ("value", "low", "high")
                                               if e in c.params[k]})
    rows = zoo.benchmark(c, models=["sdt_v1_8_512"], workers=4, ranges=True)
    r = rows[0]
    assert r["latency_vs_ref"] == pytest.approx(1.0, rel=1e-6)
    assert r["energy_vs_ref"] == pytest.approx(2.0, rel=0.02)    # coproc energy (default, not doubled) is tiny
    assert r["energy_J_low"] <= r["energy_J"] <= r["energy_J_high"]
    md = zoo.benchmark_table(rows)
    assert md.startswith("| model | chips |") and "| sdt_v1_8_512 |" in md and "(" in md.splitlines()[2]


def test_cli_benchmark(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(zoo, "names", lambda: ["spikingformer_8_512"])
    out = tmp_path / "b.json"
    rows = cli.main(["--benchmark", "--chip", "loihi2", "--workers", "4", "--json", str(out)])
    assert "| spikingformer_8_512 |" in capsys.readouterr().out
    assert json.load(open(out))[0]["model"] == rows[0]["model"] == "spikingformer_8_512"

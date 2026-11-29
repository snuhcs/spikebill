import os
import re

from spikebill import zoo

DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")   # build_release rewrites this path


def test_datasheet_covers_every_model_without_internal_ids():
    md = zoo.datasheet()
    for name in zoo.names():
        assert f"## `{name}`" in md
        for v in zoo.variants(name):
            assert f"variant `{v}`" in md
    assert not re.search(r"\bE\d+[a-z]?\b", md), "internal experiment ID in the datasheet"
    assert "(code/" not in md


def test_docs_zoo_md_is_up_to_date():
    path = os.path.join(DOCS, "zoo.md")
    if not os.path.exists(path):      # release tree without docs
        return
    with open(path) as f:
        assert f.read() == zoo.datasheet() + "\n", "regenerate docs/zoo.md from spikebill.zoo.datasheet()"


def test_zoo_files_carry_no_internal_experiment_ids():
    """The shipped graph files are data users read; internal experiment IDs (E19, ...) mean nothing outside this repo."""
    zdir = os.path.dirname(zoo.__file__)
    for f in sorted(os.listdir(zdir)):
        if f.endswith(".json"):
            with open(os.path.join(zdir, f)) as fh:
                assert not re.search(r"\bE\d+[a-z]?\b", fh.read()), f

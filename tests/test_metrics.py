import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"


def test_release_catalog_matches_published_results():
    catalog = json.loads((ROOT / "src/pelican/release.json").read_text())
    assert set(catalog) == {"Base", "RoboDojo", "assets"}
    for model in ("Base", "RoboDojo"):
        assert {"policy.json", "model.safetensors.index.json", "weights.sha256.json"} <= set(
            catalog[model]
        )
    digest = hashlib.sha256((RESULTS / "robodojo.json").read_bytes()).hexdigest()
    assert catalog["RoboDojo"]["results.json"] == digest


def test_complete_native_benchmark():
    data = json.loads((RESULTS / "robodojo.json").read_text())
    groups = data["dimensions"]
    assert len(groups) == 5
    assert sorted(t for g in groups.values() for t in g["task_names"]) == sorted(data["tasks"])
    assert len(data["tasks"]) == 42 and all(v["n"] == 150 for v in data["tasks"].values())
    assert data["completed_episodes"] == 6300
    for metric in ["sr", "score"]:
        for g in groups.values():
            assert g[metric] == pytest.approx(mean(data["tasks"][k][metric] for k in g["task_names"]))
        assert data[metric] == pytest.approx(mean(g[metric] for g in groups.values()))
        assert data[metric + "_seed_std"] == pytest.approx(
            pstdev(row[metric] for row in data["per_seed"])
        )


def test_model_card_omits_robodojo_scores():
    data = json.loads((RESULTS / "robodojo.json").read_text())
    card = (ROOT / "README.md").read_text()
    score = f"{data['score']:.2f}"
    success = f"{data['sr']:.2f}"
    assert score not in card
    assert success not in card
    published = (RESULTS / "README.md").read_text()
    assert f"**{score} ± {data['score_seed_std']:.2f}**" in published
    assert f"**{success} ± {data['sr_seed_std']:.2f}**" in published

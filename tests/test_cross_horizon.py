import hashlib
import json

import numpy as np
import pytest

from foresight.data.definitions import DEFAULT_SPLITS
from scripts.cross_horizon import main
from test_data import rgb_fixture


@pytest.fixture
def cached_run(rgb_fixture, monkeypatch):
    root, sequence, _, tracks = rgb_fixture
    monkeypatch.setenv("Work", str(root))
    monkeypatch.setitem(DEFAULT_SPLITS, "val", ("seq",))
    # A fast object at distinct, non-overlapping locations for each GT frame.
    tracks["x"] = 10 + 80 * np.arange(len(tracks))
    np.save(sequence / "object_detections/left/tracks.npy", tracks)
    folder = root / "run/val"
    folder.mkdir(parents=True)
    manifest = folder / "inventory.json"
    manifest.write_text(json.dumps(dict(split="val", groups={"all": ["seq:39", "seq:40"]})))
    assets = {f"{name}_checkpoint": dict(sha256=name) for name in ("encoder", "detector", "predictor")}
    summary = dict(config_name="direct_rgb.yaml", mode="direct", split="val", max_samples=None,
                   precision="bf16-mixed", assets=assets, horizons={},
                   inventory=dict(sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
    # h1 IoU 2/3, h2 predicts h3, h3 has no detections, h4 is exact.
    for h, ap in enumerate([0.4, 0, 0, 1], start=1):
        records = []
        for end in (40, 39):  # Deliberately different order from the inventory.
            frame = end + h
            x = 10 + 80 * (frame - 40) + {1: 6, 2: 80}.get(h, 0)
            records.append(dict(sample_id=f"seq:{end}", target_id=f"seq/{frame:06d}",
                                boxes=[] if h == 3 else [[x, 20, x + 30, 60]],
                                class_ids=[] if h == 3 else [2], scores=[] if h == 3 else [0.9]))
        (folder / f"h{h}_predictions.json").write_text(json.dumps(dict(predictions=records)))
        summary["horizons"][str(h)] = dict(all=dict(metadata=dict(num_samples=2),
                                                     metrics=dict(AP=ap, AP75=int(h == 4))))
    (folder / "metrics.json").write_text(json.dumps(summary))
    return root, folder


def test_cross_horizon_matches_cutoffs_and_keeps_sources(cached_run, capsys):
    root, folder = cached_run
    before = {file: file.read_bytes() for file in folder.iterdir()}
    main(["--input-dir", "run", "--data-root", str(root)])
    ap, ap75 = capsys.readouterr().out.split("### AP75")
    assert "| +50 ms | 40.000 |" in ap
    assert "| +50 ms | 0.000 |" in ap75
    for table in (ap, ap75):
        assert "| +100 ms | 0.000 | 0.000 | 100.000 | 0.000 |" in table
        assert "| +150 ms | 0.000 | 0.000 | 0.000 | 0.000 |" in table
        assert "| +200 ms | 0.000 | 0.000 | 0.000 | 100.000 |" in table
        assert "/ +0.000 / -100.000 / +100.000" in table
    assert {file: file.read_bytes() for file in folder.iterdir()} == before


@pytest.mark.parametrize("error", ["Wrong source target", "Missing", "diagonal"])
def test_cross_horizon_rejects_inconsistent_cache(cached_run, error):
    root, folder = cached_run
    path = folder / ("metrics.json" if error == "diagonal" else "h1_predictions.json")
    data = json.loads(path.read_text())
    if error == "diagonal":
        data["horizons"]["1"]["all"]["metrics"]["AP"] = 0.9
    elif error == "Missing":
        data["predictions"].pop()
    else:
        data["predictions"][0]["target_id"] = "seq/000042"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        main(["--input-dir", str(folder), "--data-root", str(root)])

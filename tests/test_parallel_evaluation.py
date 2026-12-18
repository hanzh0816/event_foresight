"""Compare serial and spawned evaluation on a small DSEC fixture without GPU weights."""

from functools import partial
import json

import numpy as np
import pytest
import torch

from foresight.data.definitions import DEFAULT_SPLITS
from foresight.evaluation.horizons import _batch_shards, evaluate_horizons
from foresight.export_dashboard import read_results
from test_data import rgb_fixture


@pytest.mark.parametrize("count,batch_size,devices,lengths", [
    (1, 4, 8, [1]),
    (5, 2, 8, [2, 2, 1]),
    (17, 2, 2, [10, 7]),
    (24, 3, 4, [6, 6, 6, 6]),
    (17, 2, 1, [17]),
])
def test_no_padding_and_original_batch_boundaries(count, batch_size, devices, lengths):
    shards = _batch_shards(count, batch_size, devices)
    assert list(map(len, shards)) == lengths
    assert [i for part in shards for i in part] == list(range(count))
    assert all(part.start % batch_size == 0 for part in shards)


class _TinyModel:
    grid_size = (1, 1)

    @property
    def forecaster(self):
        return self

    def encode_latents(self, rgb):
        return rgb[:, :1, :1, 0]

    def forecast(self, rgb, events, *, horizon_steps):
        last = self.encode_latents(rgb[:, -1])
        return last[:, None] + torch.arange(1, horizon_steps + 1).reshape(1, -1, 1, 1)

    def detector(self, features):
        boxes = torch.tensor([25/640, 40/480, 30/640, 40/480]).repeat(len(features), 1, 1)
        return dict(pred_logits=features.expand(-1, -1, 3), pred_boxes=boxes)


def _load_cpu(config, rank, *, reference):
    # This top-level factory is pickled by torch.multiprocessing.spawn.
    model = _TinyModel()
    (config["output"] / f"loaded-{rank}").touch(exist_ok=False)
    return model, "cpu", None if reference else model.forecast


@pytest.mark.parametrize("reference", [False, True])
def test_spawn_matches_serial_caches_groups_and_export(rgb_fixture, monkeypatch, reference):
    root, sequence, times, tracks = rgb_fixture
    for split in ("val", "test"):
        monkeypatch.setitem(DEFAULT_SPLITS, split, ("seq",))
    (root / "test").symlink_to(root / "train", target_is_directory=True)
    # Six valid cutoffs, capped at five globally. Test has only one batch.
    tracks = np.repeat(tracks[:1], 9)
    tracks["t"] = times[36:]
    np.save(sequence / "object_detections/left/tracks.npy", tracks)
    cfg = dict(
        data=dict(root=root, num_workers=0, image_size=[28, 42], sample_history_frames=4, test_stride=4),
        model=dict(encoder_checkpoint=__file__, detector_checkpoint=__file__,
                   predictor_checkpoint=None if reference else __file__),
        evaluation=dict(batch_size=2), runtime=dict(precision="32-true"),
    )
    mode = "future_reference" if reference else "autoregressive"
    serial, parallel = root / "serial", root / "parallel"
    for devices, output in ((1, serial), (2, parallel)):
        monkeypatch.setattr(torch.cuda, "device_count", lambda: devices)
        evaluate_horizons(dict(cfg, output=output), ("val", "test"), output,
                          config_name="tiny.yaml", load=partial(_load_cpu, reference=reference),
                          mode=mode, max_samples=5)
        assert len(list(output.glob("loaded-*"))) == devices
    for split, size in (("val", 5), ("test", 2)):
        folder = parallel / split
        assert not any(path.is_dir() for path in folder.iterdir())
        manifest = json.loads((folder / "inventory.json").read_text())
        assert len(manifest["groups"]["all"]) == size
        for name in ("inventory.json", *(f"h{h}_predictions.json" for h in range(1, 5))):
            assert (folder / name).read_bytes() == (serial / split / name).read_bytes()
        for h in range(1, 5):
            cache = json.loads((folder / f"h{h}_predictions.json").read_text())
            assert [p["sample_id"] for p in cache["predictions"]] == manifest["groups"]["all"]
            assert (cache["region_totals"] is None) == reference
    assert len(read_results(parallel)) == 24
    assert read_results(parallel) == read_results(serial)

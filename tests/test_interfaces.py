"""Public entry points use private dependencies and explicit configuration."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from foresight.models.checkpoints import load_predictor, TRAINING_FORMAT
from foresight.models.rvt import RVTEventEncoder
from foresight.config import ROOT, load_config
from foresight.evaluation.runner import read_sample_ids


@pytest.fixture(autouse=True)
def runtime_root(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    monkeypatch.setenv("Work", str(root))
    return root


def test_imports_from_unrelated_directory_without_unused_dependencies(tmp_path):
    script = '''
import importlib.abc
import sys
class BlockUnusedDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'dinov2', 'dsec_data', 'einops'}:
            raise AssertionError('forbidden runtime dependency: '+fullname)
sys.meta_path.insert(0,BlockUnusedDependencies())
import foresight.infer
assert 'lightning' not in sys.modules
import foresight.evaluate
import foresight.train
from foresight.config import load_config
assert load_config('configs/detector.yaml')['model']['encoder_checkpoint'].endswith('dinov2_vitb14_reg4_pretrain.pth')
'''
    # Bound native thread pools in this fresh process, as in the CPU model tests.
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_config_source_is_project_relative_and_assets_use_work(tmp_path, monkeypatch, runtime_root):
    monkeypatch.chdir(tmp_path)
    config = load_config("configs/detector.yaml")
    assert Path(config["model"]["encoder_checkpoint"]) == runtime_root / "models/dino_world/dinov2_vitb14_reg4_pretrain.pth"
    assert Path(config["data"]["root"]) == runtime_root / "DSEC"
    assert Path(config["output_dir"]) == runtime_root / "outputs/v31_detector"
    assert config["data"]["image_size"] == [448, 896]
    assert config["runtime"]["encoder_chunk_size"] == 1


@pytest.mark.parametrize("key", ["dinof_checkpoint", "unknown_option"])
def test_config_rejects_unsupported_model_options(tmp_path, key):
    config = {"model": {"encoder_checkpoint": "unused.pth", key: None}}
    path = tmp_path / "unsupported.yaml"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=key):
        load_config(path)


def test_config_accepts_separate_shared_head_and_predictor_paths(tmp_path, runtime_root):
    config = {"model": {"encoder_checkpoint": "encoder.pth", "predictor_checkpoint": "predictor.ckpt",
                        "detector_checkpoint": "head.ckpt"}}
    path = tmp_path / "shared-head.yaml"
    path.write_text(json.dumps(config))
    loaded = load_config(path)
    for key in ("encoder_checkpoint", "predictor_checkpoint", "detector_checkpoint"):
        assert Path(loaded["model"][key]) == runtime_root / config["model"][key]


def test_event_config_derives_channels_alignment_and_zero_gate_initializer(tmp_path):
    config = {"model": {"encoder_checkpoint": "encoder.pth", "rgb_checkpoint": "rgb.ckpt",
                        "event": {"enabled": True}}, "data": {"event_bins": 5}}
    path = tmp_path / "event.yaml"
    path.write_text(json.dumps(config))
    loaded = load_config(path)
    assert loaded["model"]["event"]["in_channels"] == 10
    assert loaded["model"]["event"]["input_size"] == [512, 1024]
    assert loaded["model"]["predictor"]["gate_init"] == 0.0


@pytest.mark.parametrize("override,message", [
    ({"in_channels": 10}, "2 \\* event_bins"),
    ({"input_size": [256, 512]}, "stride-16 grid"),
])
def test_event_config_rejects_voxel_or_spatial_contract_mismatch(tmp_path, override, message):
    config = {"model": {"encoder_checkpoint": "encoder.pth", "event": dict(enabled=True, **override)}}
    path = tmp_path / "bad-event.yaml"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        load_config(path)


@pytest.mark.parametrize("size,depths,params", [
    ("m", [1, 1, 1, 1], 32_926_656),
    ("l", [1, 1, 2, 2], 50_655_936),
])
def test_m1_rvt_scale_configs(runtime_root, size, depths, params):
    train = load_config(f"configs/event_no_align_rvt_{size}_8gpu.yaml")
    base = load_config("configs/event_no_align_beta01.yaml")
    run = runtime_root / "outputs" / f"v31_m1_rvt_{size}"
    assert Path(train["output_dir"]) == run
    assert train["model"]["predictor"] == base["model"]["predictor"]
    assert train["optimization"] == dict(base["optimization"], accumulation_steps=2)
    assert 8 * train["data"]["batch_size"] * train["optimization"]["accumulation_steps"] == 64

    event = train["model"]["event"].copy()
    assert event.pop("enabled")
    assert event["num_blocks"] == depths
    with torch.device("meta"):
        encoder = RVTEventEncoder(**event)
    assert encoder.output_grid == (32, 64)
    assert encoder.architecture["heads"] == (4, 8, 16, 32)
    assert sum(p.numel() for p in encoder.parameters()) == params

    for split, suffix in (("val", ""), ("test", "_test")):
        config = load_config(f"configs/evaluate_m1_rvt_{size}{suffix}.yaml")
        reference = load_config(f"configs/evaluate_m1_beta01{suffix}.yaml")
        assert config["model"] == dict(
            train["model"], predictor_checkpoint=str(run / "checkpoints/best.ckpt"),
            detector_checkpoint=reference["model"]["detector_checkpoint"],
        )
        assert config["evaluation"] == dict(reference["evaluation"], output=f"{run}_{split}.json")


def test_manifest_preserves_order_and_rejects_duplicates(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"val": {"sample_ids": ["sequence:41", "sequence:39"]}}))
    assert read_sample_ids(path, "val") == ["sequence:41", "sequence:39"]
    path.write_text(json.dumps(["a", "a"]))
    with pytest.raises(ValueError, match="unique"):
        read_sample_ids(path, "val")


def test_predictor_load_preserves_frozen_coordinate_contract(tmp_path):
    holder = nn.Module()
    holder.encoder = nn.Linear(2, 2)
    holder.architecture = {"name": "tiny-world"}
    holder.predictor = nn.Linear(1, 1)
    state = {f"forecaster.{key}": value.clone() for key, value in holder.state_dict().items()}
    state['forecaster.predictor.bias'] = state['forecaster.predictor.bias'] + 1
    saved = dict(foresight_format=TRAINING_FORMAT, stage="predictor", state_dict=state,
                 forecaster_architecture=deepcopy(holder.architecture))
    path = tmp_path / "predictor.ckpt"
    torch.save(saved, path)
    expected = state['forecaster.predictor.bias']
    load_predictor(holder.predictor, path, forecaster=holder)
    assert torch.equal(holder.predictor.bias, expected)
    before = deepcopy(holder.predictor.state_dict())
    state['forecaster.encoder.weight'] = state['forecaster.encoder.weight'] + 1
    torch.save(saved, path)
    with pytest.raises(ValueError, match="different frozen encoder"):
        load_predictor(holder.predictor, path, forecaster=holder)
    assert all(torch.equal(before[k], v) for k, v in holder.predictor.state_dict().items())

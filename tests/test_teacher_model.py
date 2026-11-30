"""Centered-window teacher shape, independence and gradient contracts."""

from copy import deepcopy

import pytest
import torch

from foresight.models.teacher import EventDINOTeacher


def tiny_teacher(**kwargs):
    return EventDINOTeacher(
        image_size=(28, 56),
        event_options=dict(
            in_channels=4, input_size=(32, 64), channels=(8, 16, 24, 32),
            fpn_channels=16, partition_size=(2, 2), layer_scale=0.1,
        ),
        **kwargs,
    )


def test_default_teacher_retains_full_rvt_s_and_dino_grid():
    with torch.device("meta"):
        model = EventDINOTeacher()
    assert model.grid_size == model.event_encoder.output_grid == (32, 64)
    assert model.feature_dim == 768
    assert model.architecture["event_encoder"]["channels"] == (48, 96, 192, 384)
    assert model.architecture["event_encoder"]["num_blocks"] == (1, 1, 1, 1)
    assert model.architecture["event_encoder"]["heads"] == (2, 4, 8, 16)
    assert model.architecture["event_encoder"]["output_stride"] == 16
    assert all(name.startswith("event_encoder.") for name, _ in model.named_parameters())
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_teacher_outputs_dino_tokens_and_backpropagates_to_each_stage():
    torch.manual_seed(11)
    model = tiny_teacher()
    events = torch.randn(2, 4, 32, 64, requires_grad=True)
    features = model(events)
    assert features.shape == (2, 8, 768)
    target = torch.randn_like(features)
    torch.nn.functional.smooth_l1_loss(features, target).backward()
    assert events.grad.isfinite().all() and events.grad.abs().sum() > 0
    for stage in model.event_encoder.stages:
        for weight in (stage.downsample.weight, stage.lstm.gates.weight,
                       stage.blocks[0][0].qkv.weight, stage.blocks[0][1].qkv.weight):
            assert weight.grad.isfinite().all() and weight.grad.abs().sum() > 0
    projection = model.event_encoder.projection[0].weight
    assert projection.grad.isfinite().all() and projection.grad.abs().sum() > 0


def test_samples_and_successive_windows_are_independent():
    torch.manual_seed(12)
    model = tiny_teacher().eval()
    events = torch.randn(3, 4, 32, 64)
    with torch.no_grad():
        together = model(events)
        model(torch.randn_like(events) * 100)
        repeated = model(events)
        independent = torch.cat([model(sample[None]) for sample in events])
        changed = events.clone()
        changed[1] += 10
        altered = model(changed)
    torch.testing.assert_close(repeated, together, atol=0, rtol=0)
    torch.testing.assert_close(independent, together, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(altered[[0, 2]], together[[0, 2]], atol=0, rtol=0)
    assert not torch.allclose(altered[1], together[1])


@pytest.mark.parametrize("autocast_dtype", [None, torch.bfloat16])
def test_checkpointing_preserves_forward_and_all_parameter_gradients(autocast_dtype):
    torch.manual_seed(13)
    normal = tiny_teacher()
    recomputed = deepcopy(normal)
    recomputed.activation_checkpointing = True
    events = torch.randn(2, 4, 32, 64)
    target = torch.randn(2, 8, 768)
    with torch.autocast("cpu", dtype=autocast_dtype, enabled=autocast_dtype is not None):
        a, b = normal(events), recomputed(events)
        loss_a = torch.nn.functional.smooth_l1_loss(a.float(), target)
        loss_b = torch.nn.functional.smooth_l1_loss(b.float(), target)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    loss_a.backward()
    loss_b.backward()
    for (name, lhs), (_, rhs) in zip(normal.named_parameters(), recomputed.named_parameters(), strict=True):
        assert lhs.grad is not None and rhs.grad is not None, name
        torch.testing.assert_close(lhs.grad, rhs.grad, atol=0, rtol=0, msg=name)


def test_architecture_and_state_round_trip(tmp_path):
    torch.manual_seed(14)
    model = tiny_teacher().eval()
    path = tmp_path / "teacher.pt"
    torch.save(dict(architecture=model.architecture, state_dict=model.state_dict()), path)
    payload = torch.load(path, weights_only=True)
    architecture = payload["architecture"]
    restored = EventDINOTeacher.from_architecture(architecture).eval()
    restored.load_state_dict(payload["state_dict"], strict=True)
    events = torch.randn(1, 4, 32, 64)
    with torch.no_grad():
        torch.testing.assert_close(model(events), restored(events), atol=0, rtol=0)
    assert restored.architecture == model.architecture


@pytest.mark.parametrize("key,value", [("model", "other"), ("feature_space", "pca"), ("feature_dim", 256)])
def test_teacher_rejects_incompatible_checkpoint_metadata(key, value):
    architecture = tiny_teacher().architecture
    architecture[key] = value
    with pytest.raises(ValueError, match="Incompatible"):
        EventDINOTeacher.from_architecture(architecture)


@pytest.mark.parametrize("shape", [(2, 1, 4, 32, 64), (2, 4, 64, 32), (2, 20, 32, 64), (0, 4, 32, 64)])
def test_teacher_rejects_sequences_and_incompatible_voxels(shape):
    with pytest.raises(ValueError, match="Teacher events must have shape"):
        tiny_teacher()(torch.randn(shape))


def test_teacher_rejects_rgb_and_integer_inputs():
    model = tiny_teacher()
    with pytest.raises(TypeError):
        model(torch.randn(2, 4, 32, 64), rgb=torch.randn(2, 3, 28, 56))
    with pytest.raises(ValueError, match="floating-point"):
        model(torch.zeros(2, 4, 32, 64, dtype=torch.int64))


def test_teacher_accepts_project_event_config_and_round_trips_architecture():
    with torch.device("meta"):
        model = EventDINOTeacher(event_options={"enabled": True})
        restored = EventDINOTeacher.from_architecture(model.architecture)
    assert restored.architecture == model.architecture
    assert "enabled" not in model.architecture["event_encoder"]
    with pytest.raises(ValueError, match="event.enabled=True"):
        EventDINOTeacher(event_options={"enabled": False})


@pytest.mark.parametrize("options,match", [
    ({"output_stride": 32}, "full-resolution"),
    ({"feature_dim": 256}, "768-dimensional"),
    ({"input_size": (256, 512)}, "exactly match"),
])
def test_teacher_requires_native_full_resolution_dino_feature_space(options, match):
    with torch.device("meta"), pytest.raises(ValueError, match=match):
        EventDINOTeacher(event_options=options)

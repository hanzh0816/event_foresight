"""Temporal event paths, physical time, deformable geometry and checkpointing."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from foresight.models import dinov2_teacher
from foresight.models.temporal_teacher import (
    DEFAULT_TEMPORAL_OPTIONS, TargetTimeDeformableAttention, TemporalDINOv2EventTeacher,
)
from test_dinov2_teacher_model import TinyBackbone, TinyFrozenEncoder


@pytest.fixture
def temporal_factory(monkeypatch):
    monkeypatch.setattr(dinov2_teacher, "vit_base", lambda **kwargs: TinyBackbone())

    def create(**kwargs):
        options = dict(temporal_dim=16, temporal_heads=2, temporal_depth=2,
                       temporal_adapter_channels=[4, 8, 8], deformable_heads=2,
                       deformable_points=2, time_slice_chunk=3, attention_site_chunk=3,
                       local_bins=5, context_bins=4)
        options.update(kwargs.pop("temporal_options", {}))
        return TemporalDINOv2EventTeacher(
            image_size=(28, 56), event_options=dict(in_channels=4, input_size=(32, 64)),
            adapter_channels=(4, 8, 8), temporal_options=options, **kwargs,
        )

    return create


def inputs(batch=2, *, requires_grad=False):
    return (torch.randn(batch, 4, 32, 64, requires_grad=requires_grad),
            {"local": torch.randn(batch, 5, 2, 32, 64, requires_grad=requires_grad),
             "context": torch.randn(batch, 4, 2, 32, 64, requires_grad=requires_grad)})


def test_default_architecture_has_explicit_physical_time_and_pretrained_spatial_backbone():
    with torch.device("meta"):
        model = TemporalDINOv2EventTeacher()
    assert model.grid_size == (32, 64)
    assert len(model.backbone.blocks) == 12
    assert model.temporal_adapter.in_channels == 2
    assert model.temporal_adapter.projection.out_channels == 192
    assert model.relative_time_us.shape == (45,)
    assert model.event_encoder is model.event_adapter
    assert model.architecture["temporal_options"] == DEFAULT_TEMPORAL_OPTIONS
    assert all(p.requires_grad for p in model.parameters())


def test_temporal_bins_remain_separate_and_time_is_measured_in_microseconds(temporal_factory):
    model = temporal_factory().eval()
    torch.testing.assert_close(model.relative_time_us, torch.tensor([-20000., -10000., 0., 10000., 20000.,
                                                                   -75000., -25000., 25000., 75000.]))
    assert model.scale_indices.tolist() == [0] * 5 + [1] * 4
    centered, temporal = inputs()
    seen = []
    hook = model.temporal_blocks[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].shape))
    with torch.no_grad():
        result = model(centered, temporal)
    hook.remove()
    assert result.shape == (2, 8, 768)
    assert seen == [torch.Size([2, 9, 8, 16])]


def test_frozen_rgb_target_is_independent_and_all_new_paths_have_gradients(temporal_factory):
    torch.manual_seed(109)
    encoder = TinyFrozenEncoder()
    target_state = deepcopy(encoder.state_dict())
    model = temporal_factory(encoder=encoder)
    centered, temporal = inputs(requires_grad=True)
    target = torch.randn(2, 8, 768)
    prediction = model(centered, temporal)
    torch.nn.functional.smooth_l1_loss(prediction, target).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all(), name
        assert parameter.grad.abs().sum() > 0, name
    for events in (centered, *temporal.values()):
        assert events.grad is not None and events.grad.isfinite().all()
        assert events.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
    for name, value in encoder.state_dict().items():
        torch.testing.assert_close(value, target_state[name], atol=0, rtol=0)
    assert all(p.untyped_storage().data_ptr() != dict(encoder.backbone.named_parameters())[name].untyped_storage().data_ptr()
               for name, p in model.backbone.named_parameters())


def test_event_order_past_and_future_change_prediction_without_cross_example_state(temporal_factory):
    torch.manual_seed(110)
    model = temporal_factory().eval()
    centered, temporal = inputs()
    with torch.no_grad():
        baseline = model(centered, temporal)
        reversed_time = model(centered, {key: value.flip(1) for key, value in temporal.items()})
        past, future = deepcopy(temporal), deepcopy(temporal)
        past["context"][:, 0] *= 0
        future["context"][:, -1] *= 0
        assert not torch.allclose(model(centered, past), baseline, atol=1e-7, rtol=1e-7)
        assert not torch.allclose(model(centered, future), baseline, atol=1e-7, rtol=1e-7)
        assert not torch.allclose(reversed_time, baseline, atol=1e-7, rtol=1e-7)
        model(*inputs())
        torch.testing.assert_close(model(centered, temporal), baseline, atol=0, rtol=0)
        independent = torch.cat([model(centered[i:i+1], {key: value[i:i+1] for key, value in temporal.items()})
                                 for i in range(2)])
        torch.testing.assert_close(independent, baseline, atol=2e-5, rtol=1e-4)
        changed = deepcopy(temporal)
        changed["context"][1] *= 100
        altered = model(centered, changed)
        torch.testing.assert_close(altered[0], baseline[0], atol=0, rtol=0)
    with pytest.raises(TypeError):
        model(centered, temporal, rgb=torch.randn(2, 3, 28, 56))


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
def test_checkpoint_and_autocast_match_forward_and_backward(temporal_factory, dtype):
    torch.manual_seed(111)
    regular = temporal_factory()
    checked = deepcopy(regular)
    checked.activation_checkpointing = True
    centered, temporal = inputs()
    target = torch.randn(2, 8, 768)
    with torch.autocast("cpu", dtype=dtype, enabled=dtype is not None):
        first, second = regular(centered, temporal), checked(centered, temporal)
        loss_first = torch.nn.functional.smooth_l1_loss(first.float(), target)
        loss_second = torch.nn.functional.smooth_l1_loss(second.float(), target)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    loss_first.backward()
    loss_second.backward()
    for (name, a), (_, b) in zip(regular.named_parameters(), checked.named_parameters(), strict=True):
        assert a.grad is not None and b.grad is not None, name
        torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0, msg=name)


def test_streamed_sampling_matches_full_time_softmax_and_chunk_sizes(temporal_factory):
    torch.manual_seed(112)
    model = temporal_factory().eval()
    other = deepcopy(model)
    other.temporal_options["time_slice_chunk"] = 100
    other.target_fusion.time_chunk = 100
    for block in other.temporal_blocks:
        block.site_chunk = 100
    centered, temporal = inputs()
    with torch.no_grad():
        torch.testing.assert_close(model(centered, temporal), other(centered, temporal), atol=2e-5, rtol=1e-4)


def test_deformable_zero_offset_samples_exact_normalized_patch_centers():
    fusion = TargetTimeDeformableAttention(4, 4, 2, 1, (2, 3), 4.0, 1)
    fusion.query_norm = nn.Identity()
    fusion.memory_norm = nn.Identity()
    with torch.no_grad():
        fusion.query_offsets.weight.zero_()
        fusion.query_offsets.bias.zero_()
        fusion.memory_offsets.weight.zero_()
        fusion.memory_offsets.bias.zero_()
        fusion.key_value.weight.zero_()
        fusion.key_value.bias.zero_()
        fusion.key_value.weight[4:] = torch.eye(4)
        fusion.output.weight.copy_(torch.eye(4))
        fusion.output.bias.zero_()
        fusion.layer_scale.fill_(1)
    queries = torch.zeros(1, 6, 4)
    memory = torch.arange(24, dtype=torch.float32).reshape(1, 1, 6, 4)
    torch.testing.assert_close(fusion(queries, memory), memory[:, 0], atol=2e-6, rtol=0)


def test_architecture_roundtrip_requires_no_rgb_encoder_or_external_weights(temporal_factory):
    model = temporal_factory(encoder=TinyFrozenEncoder()).eval()
    restored = TemporalDINOv2EventTeacher.from_architecture(model.architecture).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.architecture == model.architecture
    centered, temporal = inputs()
    with torch.no_grad():
        torch.testing.assert_close(restored(centered, temporal), model(centered, temporal), atol=0, rtol=0)
    missing = dict(model.state_dict())
    missing.pop("temporal_blocks.1.qkv.weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        restored.load_state_dict(missing, strict=True)


@pytest.mark.parametrize("edit", ["missing", "extra", "wrong_bins", "wrong_geometry", "integer"])
def test_temporal_input_contract_rejects_invalid_streams(temporal_factory, edit):
    model = temporal_factory()
    centered, temporal = inputs()
    if edit == "missing":
        temporal.pop("context")
    elif edit == "extra":
        temporal["rgb"] = torch.randn(2, 3, 28, 56)
    elif edit == "wrong_bins":
        temporal["local"] = temporal["local"][:, :-1]
    elif edit == "wrong_geometry":
        temporal["context"] = temporal["context"].transpose(-1, -2)
    else:
        temporal["local"] = temporal["local"].long()
    with pytest.raises(ValueError, match="Temporal"):
        model(centered, temporal)


@pytest.mark.parametrize("key,value", [("temporal_dim", 15), ("temporal_heads", 0),
                                       ("time_slice_chunk", True), ("local_bins", 3),
                                       ("attention_site_chunk", 65536), ("max_offset_patches", float("nan")),
                                       ("unknown", 1)])
def test_invalid_temporal_options_fail_before_backbone_allocation(temporal_factory, key, value):
    with pytest.raises(ValueError):
        temporal_factory(temporal_options={key: value})


@pytest.mark.parametrize("field,value", [("model", "old"), ("feature_space", "wrong"),
                                        ("temporal_options", {}), ("extra", 1)])
def test_incompatible_architecture_is_rejected(temporal_factory, field, value):
    architecture = deepcopy(temporal_factory().architecture)
    architecture[field] = value
    with pytest.raises(ValueError, match="Incompatible"):
        TemporalDINOv2EventTeacher.from_architecture(architecture)

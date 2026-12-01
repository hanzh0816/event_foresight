"""Pretrained event transformer initialization, token order and gradient contracts."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from foresight.models import dinov2_teacher
from foresight.models.dinov2_teacher import DINOv2EventTeacher, EventPatchAdapter
from foresight.models.encoder import BACKBONE, DINOFeatureEncoder
from foresight.models.teacher import EventDINOTeacher, build_teacher
from foresight.vendor.dinov2.models.vision_transformer import DinoVisionTransformer


class TinyBlock(nn.Module):
    """Cheap token mixing so CLS/register gradients are observable in CPU tests."""

    def __init__(self):
        super().__init__()
        self.down = nn.Linear(768, 8)
        self.up = nn.Linear(8, 768)

    def forward(self, tokens):
        update = self.up(torch.tanh(self.down(tokens)))
        return tokens + 0.1 * (update + update.mean(dim=1, keepdim=True))


class TinyBackbone(nn.Module):
    interpolate_pos_encoding = DinoVisionTransformer.interpolate_pos_encoding
    prepare_tokens_with_masks = DinoVisionTransformer.prepare_tokens_with_masks

    def __init__(self):
        super().__init__()
        self.embed_dim = 768
        self.patch_size = 14
        self.num_register_tokens = 4
        self.chunked_blocks = False
        self.interpolate_antialias = True
        self.interpolate_offset = 0.0
        self.patch_embed = nn.Conv2d(3, 768, 14, stride=14)
        self.cls_token = nn.Parameter(torch.randn(1, 1, 768) * 0.01)
        self.pos_embed = nn.Parameter(torch.randn(1, 10, 768) * 0.02)
        self.register_tokens = nn.Parameter(torch.randn(1, 4, 768) * 0.01)
        self.mask_token = nn.Parameter(torch.zeros(1, 768))
        self.blocks = nn.ModuleList(TinyBlock() for _ in range(12))
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.head = nn.Identity()

    def forward(self, rgb):
        tokens = self.patch_embed(rgb).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls_token.expand(rgb.shape[0], -1, -1), tokens), dim=1)
        tokens = tokens + self.interpolate_pos_encoding(tokens, *rgb.shape[-2:])
        tokens = torch.cat((tokens[:, :1], self.register_tokens.expand(rgb.shape[0], -1, -1),
                            tokens[:, 1:]), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)[:, 5:]


class TinyFrozenEncoder(nn.Module):
    feature_space = DINOFeatureEncoder.feature_space
    feature_dim = DINOFeatureEncoder.feature_dim
    image_size = (28, 56)

    def __init__(self):
        super().__init__()
        self.backbone = TinyBackbone()
        self.requires_grad_(False).eval()

    def forward(self, rgb):
        return self.backbone(rgb)


@pytest.fixture
def tiny_factory(monkeypatch):
    monkeypatch.setattr(dinov2_teacher, "vit_base", lambda **kwargs: TinyBackbone())

    def create(**kwargs):
        return DINOv2EventTeacher(
            image_size=(28, 56), event_options=dict(in_channels=4, input_size=(32, 64)),
            adapter_channels=(8, 16, 24), **kwargs,
        )

    return create


def test_full_default_architecture_keeps_twelve_pretrained_transformer_blocks():
    with torch.device("meta"):
        model = DINOv2EventTeacher()
    assert model.grid_size == model.event_adapter.output_grid == (32, 64)
    assert model.event_adapter.in_channels == 20
    assert len(model.backbone.blocks) == 12
    assert model.backbone.embed_dim == 768 and model.backbone.num_register_tokens == 4
    assert model.architecture["backbone"] == BACKBONE
    assert model.architecture["event_adapter"]["channels"] == [64, 128, 256]
    assert model.event_encoder is model.event_adapter
    assert not any(name.startswith("event_encoder.") for name in model.state_dict())
    assert not any(part in name for name in model.state_dict() for part in ("patch_embed", "mask_token", "head"))
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_adapter_receptive_fields_align_to_dino_patch_cell_centers():
    adapter = EventPatchAdapter(in_channels=4, input_size=(32, 64), channels=(8, 16, 24))
    center, step = 0.0, 1
    for stage in adapter.stages:
        convolution = stage[0]
        center += ((convolution.kernel_size[0] - 1) / 2 - convolution.padding[0]) * step
        step *= convolution.stride[0]
    assert center == 7.5 and step == 16
    assert adapter(torch.randn(1, 4, 32, 64)).shape == (1, 8, 768)
    # Pixel-center coordinates in the resized event and RGB images represent
    # the same positions in the shared field of view.
    for index in range(4):
        event_center = (center + step * index + 0.5) / 64
        rgb_center = (6.5 + 14 * index + 0.5) / 56
        assert event_center == rgb_center


def test_pretrained_copy_is_independent_and_every_trainable_parameter_receives_gradients(tiny_factory):
    torch.manual_seed(30)
    encoder = TinyFrozenEncoder()
    rgb = torch.randn(2, 3, 28, 56)
    original_state = deepcopy(encoder.state_dict())
    with torch.no_grad():
        original_target = encoder(rgb)
    model = tiny_factory(encoder=encoder)
    original_backbone = encoder.backbone.state_dict()
    for name, value in model.backbone.state_dict().items():
        torch.testing.assert_close(value, original_backbone[name], atol=0, rtol=0)
        assert value.untyped_storage().data_ptr() != original_backbone[name].untyped_storage().data_ptr()
    model.train()
    assert not encoder.training and not encoder.backbone.training
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    events = torch.randn(2, 4, 32, 64, requires_grad=True)
    prediction = model(events)
    assert prediction.shape == (2, 8, 768)
    torch.nn.functional.smooth_l1_loss(prediction, original_target).backward()
    assert events.grad.isfinite().all() and events.grad.abs().sum() > 0
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad and parameter.grad is not None, name
        assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0, name
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in encoder.parameters())
    optimizer.step()
    for name, value in encoder.state_dict().items():
        torch.testing.assert_close(value, original_state[name], atol=0, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(encoder(rgb), original_target, atol=0, rtol=0)
    assert any(not torch.equal(value, original_backbone[name])
               for name, value in model.backbone.state_dict().items())


def test_token_preparation_matches_dino_cls_register_and_position_order(tiny_factory):
    model = tiny_factory().eval()
    events = torch.randn(2, 4, 32, 64)
    seen = []
    hook = model.backbone.blocks[0].register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    with torch.no_grad():
        output = model(events)
        patches = model.event_adapter(events)
        positioned = torch.cat((model.backbone.cls_token.expand(2, -1, -1), patches), dim=1)
        positioned += model.backbone.interpolate_pos_encoding(positioned, 28, 56)
        expected = torch.cat((positioned[:, :1], model.backbone.register_tokens.expand(2, -1, -1),
                              positioned[:, 1:]), dim=1)
        manual = expected
        for block in model.backbone.blocks:
            manual = block(manual)
        manual = model.backbone.norm(manual)[:, 5:]
    hook.remove()
    assert seen[0].shape == (2, 13, 768)
    torch.testing.assert_close(seen[0], expected, atol=0, rtol=0)
    torch.testing.assert_close(seen[0][:, 1:5], model.backbone.register_tokens.expand(2, -1, -1), atol=0, rtol=0)
    torch.testing.assert_close(output, manual, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
def test_block_checkpointing_preserves_predictions_and_every_gradient(tiny_factory, dtype):
    torch.manual_seed(31)
    model = tiny_factory()
    checked = deepcopy(model)
    checked.activation_checkpointing = True
    events = torch.randn(2, 4, 32, 64)
    target = torch.randn(2, 8, 768)
    with torch.autocast("cpu", dtype=dtype, enabled=dtype is not None):
        regular, recomputed = model(events), checked(events)
        loss_a = torch.nn.functional.smooth_l1_loss(regular.float(), target)
        loss_b = torch.nn.functional.smooth_l1_loss(recomputed.float(), target)
    torch.testing.assert_close(regular, recomputed, atol=0, rtol=0)
    loss_a.backward()
    loss_b.backward()
    for (name, parameter), (_, checked_parameter) in zip(model.named_parameters(), checked.named_parameters(), strict=True):
        assert parameter.grad is not None and checked_parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, checked_parameter.grad, atol=0, rtol=0, msg=name)


def test_architecture_dispatch_and_state_restore_need_no_external_encoder(tiny_factory, tmp_path):
    model = tiny_factory(encoder=TinyFrozenEncoder()).eval()
    path = tmp_path / "event_teacher.pt"
    torch.save(dict(architecture=model.architecture, state_dict=model.state_dict()), path)
    payload = torch.load(path, weights_only=True)
    restored = EventDINOTeacher.from_architecture(payload["architecture"]).eval()
    assert isinstance(restored, DINOv2EventTeacher)
    restored.load_state_dict(payload["state_dict"], strict=True)
    assert restored.architecture == model.architecture
    events = torch.randn(2, 4, 32, 64)
    with torch.no_grad():
        torch.testing.assert_close(restored(events), model(events), atol=0, rtol=0)
    incomplete = dict(payload["state_dict"])
    incomplete.pop("backbone.blocks.11.up.weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        restored.load_state_dict(incomplete, strict=True)


def test_event_encoder_has_no_rgb_input_or_persistent_sample_state(tiny_factory):
    model = tiny_factory().eval()
    events = torch.randn(3, 4, 32, 64)
    with torch.no_grad():
        baseline = model(events)
        model(torch.randn_like(events) * 100)
        repeated = model(events)
        independent = torch.cat([model(item[None]) for item in events])
        changed = events.clone()
        changed[1] += torch.randn_like(changed[1]) * 10
        altered = model(changed)
    torch.testing.assert_close(repeated, baseline, atol=0, rtol=0)
    torch.testing.assert_close(independent, baseline, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(altered[[0, 2]], baseline[[0, 2]], atol=0, rtol=0)
    assert not torch.allclose(altered[1], baseline[1])
    with pytest.raises(TypeError):
        model(events, rgb=torch.randn(3, 3, 28, 56))


@pytest.mark.parametrize("shape", [(2, 1, 4, 32, 64), (2, 4, 64, 32), (2, 3, 32, 64), (0, 4, 32, 64)])
def test_event_shape_is_strict(tiny_factory, shape):
    with pytest.raises(ValueError, match="Teacher events must have shape"):
        tiny_factory()(torch.randn(shape))


def test_event_voxels_must_be_floating_point(tiny_factory):
    with pytest.raises(ValueError, match="floating-point"):
        tiny_factory()(torch.zeros(2, 4, 32, 64, dtype=torch.int64))


@pytest.mark.parametrize("field,value", [
    ("model", "other"), ("feature_space", "pca"), ("feature_dim", 128),
    ("backbone", {}), ("event_adapter", {}), ("unexpected", 1),
])
def test_architecture_rejects_incompatible_metadata(tiny_factory, field, value):
    architecture = deepcopy(tiny_factory().architecture)
    architecture[field] = value
    with pytest.raises(ValueError, match="Incompatible"):
        DINOv2EventTeacher.from_architecture(architecture)


@pytest.mark.parametrize("field,value", [("strides", [2, 2, 4]), ("kernels", [7, 3, 3]),
                                         ("paddings", [3, 1, 1]), ("normalization", "batchnorm"),
                                         ("unknown", 3)])
def test_architecture_rejects_modified_adapter_semantics(tiny_factory, field, value):
    architecture = deepcopy(tiny_factory().architecture)
    architecture["event_adapter"][field] = value
    with pytest.raises(ValueError, match="Incompatible"):
        DINOv2EventTeacher.from_architecture(architecture)


@pytest.mark.parametrize("channels", [[32, 64], [32, 64, 0], [32, True, 64], "small"])
def test_adapter_rejects_invalid_channel_recipe(channels):
    with pytest.raises(ValueError, match="three positive integers"):
        EventPatchAdapter(channels=channels)


def test_factory_initializes_dino_and_ignores_inherited_rvt_structure(tiny_factory):
    config = dict(
        data=dict(image_size=[28, 56]), optimization=dict(activation_checkpointing=True),
        model=dict(teacher=dict(type="dinov2_adapter", adapter_channels=[8, 16, 24]),
                   event=dict(enabled=True, in_channels=4, input_size=[32, 64],
                              channels=[48, 96, 192, 384], heads=[2, 4, 8, 16])),
    )
    teacher = build_teacher(config, encoder=TinyFrozenEncoder())
    assert isinstance(teacher, DINOv2EventTeacher) and teacher.activation_checkpointing
    assert teacher.architecture["event_adapter"]["channels"] == [8, 16, 24]
    with pytest.raises(ValueError, match="pretrained encoder"):
        build_teacher(config, encoder=None)
    config["model"]["teacher"]["type"] = "unknown"
    with pytest.raises(ValueError, match="Unsupported teacher type"):
        build_teacher(config, encoder=TinyFrozenEncoder())


def test_factory_keeps_rvt_default_compatible():
    config = dict(data=dict(image_size=[448, 896]), model=dict(event=dict(enabled=True)), optimization={})
    with torch.device("meta"):
        teacher = build_teacher(config, encoder=None)
    assert isinstance(teacher, EventDINOTeacher)
    assert teacher.architecture["model"] == "event-dino-teacher-v3"

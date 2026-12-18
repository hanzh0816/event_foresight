"""Small CPU checks for aligned Event keys in Direct RGB attention."""

import pytest
import torch

from foresight.models.checkpoints import TRAINING_FORMAT, load_predictor
from foresight.models.predictor import DINOWorldPredictor
from test_dino_world import cpu_threads


def predictor(**options):
    return DINOWorldPredictor(grid_size=(2, 3), history_length=2, feature_dim=12,
                              hidden_dim=128, heads=2, depth=1, query_chunk_size=4,
                              event_enabled=True, **options)


def test_zero_alpha_preserves_legacy_model_and_learns_with_checkpointing(tmp_path):
    torch.manual_seed(12)
    original, guided = predictor(), predictor(event_guided_keys=True)
    assert "event_guided_keys" not in original.architecture
    assert guided.architecture["event_guided_keys"] is True
    missing, extra = guided.load_state_dict(original.state_dict(), strict=False)
    assert missing == ["blocks.0.event_key_alpha"] and not extra
    alpha = guided.blocks[0].event_key_alpha
    assert alpha.item() == 0
    guided.activation_checkpointing = True
    inputs = dict(history=torch.randn(1, 2, 6, 12), event_context=torch.randn(1, 2, 6, 12),
                  context_times=torch.tensor([0., .05]), query_times=torch.tensor([.1, .25]))
    result = guided.predict_at(**inputs)
    torch.testing.assert_close(result, original.predict_at(**inputs), rtol=0, atol=0)
    result.square().mean().backward()
    assert torch.isfinite(alpha.grad) and alpha.grad.abs() > 0

    with torch.no_grad():
        alpha.fill_(0.4)
    path = tmp_path / "guided.ckpt"
    state = {"forecaster.predictor." + k: v for k, v in guided.state_dict().items()}
    torch.save(dict(foresight_format=TRAINING_FORMAT, stage="predictor", state_dict=state), path)
    restored = predictor(event_guided_keys=True)
    load_predictor(restored, path)
    torch.testing.assert_close(restored.predict_at(**inputs), guided.predict_at(**inputs))


def test_guidance_only_adds_projected_event_keys_and_respects_cutoff():
    torch.manual_seed(21)
    guided = predictor(event_guided_keys=True, gate_init=0.)
    reference = predictor(gate_init=0.)
    reference.load_state_dict(guided.state_dict(), strict=False)
    with torch.no_grad():
        guided.blocks[0].event_key_alpha.fill_(0.7)
    rgb = torch.randn(1, 2, 6, 12)
    events = torch.randn_like(rgb, requires_grad=True)
    inputs = dict(history=rgb, event_context=events, context_times=torch.tensor([0., .05]),
                  query_times=torch.tensor([.1, .25]), observation_times=torch.tensor([0., .05]))
    calls = []
    with guided.blocks[0].event_attention.kv.register_forward_hook(lambda *args: calls.append(1)):
        actual = guided.predict_at(**inputs)
    assert len(calls) == 1
    with torch.no_grad():
        assert not torch.allclose(actual, reference.predict_at(**inputs))
        event = reference.blocks[0].event_attention
        tokens = reference.event_proj(events.flatten(1, 2))
        event_key, _ = event.kv(event.context_norm(tokens)).chunk(2, -1)

        # Independent reference: modify only the key half, before head splitting and RoPE.
        def add_key(module, args, output):
            key, value = output.chunk(2, -1)
            return torch.cat((key + 0.7 * event_key, value), dim=-1)

        with reference.blocks[0].rgb_attention.kv.register_forward_hook(add_key):
            torch.testing.assert_close(actual, reference.predict_at(**inputs))
    actual[:, 0].square().mean().backward()
    assert events.grad[:, 0].abs().sum() > 0
    assert torch.count_nonzero(events.grad[:, 1]) == 0


@pytest.mark.parametrize("override", [dict(event_times=torch.tensor([0., .04])),
                                      dict(event_grid_size=(3, 2))])
def test_guidance_rejects_misaligned_tokens_even_when_counts_match(override):
    model = predictor(event_guided_keys=True)
    rgb = torch.randn(1, 2, 6, 12)
    with pytest.raises(ValueError):
        model.predict_at(rgb, torch.tensor([0., .05]), torch.tensor([.1]),
                         event_context=torch.randn_like(rgb), **override)

"""History-conditioned queries must preserve the per-target observation boundary."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from foresight.config import load_config
from foresight.models.checkpoints import validate_forecaster
from foresight.models.predictor import DINOWorldPredictor, PREDICTOR_DEFAULTS


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def predictor(**options):
    settings = dict(grid_size=(2, 3), feature_dim=64, hidden_dim=64, heads=1,
                    depth=2, mlp_ratio=2., query_chunk_size=0, query_init="history")
    settings.update(options)
    return DINOWorldPredictor(**settings).eval()


def capture_queries(model):
    queries = []
    handle = model.blocks[0].register_forward_pre_hook(
        lambda module, inputs: queries.append(inputs[0].detach().clone()))
    return queries, handle


def test_parallel_queries_start_from_their_own_observed_frame_and_output_stays_absolute():
    model = predictor()
    history = torch.randn(2, 4, 6, 64)
    times = torch.tensor([0., .05, .1, .15], dtype=torch.float64)
    seen, handle = capture_queries(model)
    with torch.no_grad():
        model.output_proj.weight.zero_()
        model.output_proj.bias.zero_()
    result = model.predict_sequence(history, times, times + .05)
    handle.remove()
    torch.testing.assert_close(seen[0], history.flatten(1, 2) + model.query_token)
    assert isinstance(model.history_query_proj, nn.Identity)
    assert not any(name.startswith("history_query_proj.") for name in model.state_dict())
    assert torch.count_nonzero(result) == 0  # There is no output skip from history.


def test_explicit_nonmonotonic_cutoffs_select_latest_visible_frame():
    model = predictor()
    history = torch.randn(2, 4, 6, 64)
    times = torch.tensor([0., .05, .1, .15], dtype=torch.float64)
    seen, handle = capture_queries(model)
    model.predict_at(history, times, torch.tensor([.2, .25, .3, .35]),
                     observation_times=torch.tensor([.11, .01, .15, .07], dtype=torch.float64))
    handle.remove()
    expected = history[:, [2, 0, 3, 1]].flatten(1, 2) + model.query_token
    torch.testing.assert_close(seen[0], expected)


@pytest.mark.parametrize("explicit_cutoff", [False, True])
def test_history_query_rejects_missing_causal_anchor(explicit_cutoff):
    model = predictor()
    history = torch.randn(1, 4, 6, 64)
    times = torch.tensor([0., .05, .1, .15])
    options = dict(observation_times=torch.tensor([-.01])) if explicit_cutoff else {}
    query = torch.tensor([.2 if explicit_cutoff else 0.])
    with pytest.raises(ValueError, match="history query initialization requires RGB"):
        model.predict_at(history, times, query, **options)


def test_rollout_queries_use_previous_prediction_after_first_step():
    model = predictor()
    history = torch.randn(2, 4, 6, 64)
    seen, handle = capture_queries(model)
    result = model.rollout(history, torch.tensor([0., .05, .1, .15]),
                           torch.tensor([.2, .25, .3]))
    handle.remove()
    anchors = [history[:, -1], result[:, 0], result[:, 1]]
    assert len(seen) == len(anchors)
    for actual, anchor in zip(seen, anchors, strict=True):
        torch.testing.assert_close(actual, anchor + model.query_token)


def test_learned_default_retains_old_weights_and_architecture_contract():
    assert PREDICTOR_DEFAULTS["query_init"] == "learned"
    torch.manual_seed(103)
    implicit = DINOWorldPredictor(grid_size=(2, 3), feature_dim=64, hidden_dim=64,
                                  heads=1, depth=2, mlp_ratio=2., query_chunk_size=0)
    torch.manual_seed(103)
    explicit = predictor(query_init="learned")
    assert implicit.architecture == explicit.architecture
    assert "query_init" not in implicit.architecture
    assert implicit.state_dict().keys() == explicit.state_dict().keys()
    assert not any(name.startswith("history_query_proj.") for name in implicit.state_dict())
    for name, value in implicit.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("saved_mode,target_mode", [("learned", "history"), ("history", "learned")])
def test_checkpoint_contract_rejects_different_query_semantics(saved_mode, target_mode):
    source, target = predictor(query_init=saved_mode), predictor(query_init=target_mode)
    # Equal feature/hidden dimensions have identical tensor schemas; metadata
    # must still reject the incompatible query semantics before loading weights.
    assert source.state_dict().keys() == target.state_dict().keys()
    saved = {"forecaster_architecture": {"predictor": deepcopy(source.architecture)}}
    same = SimpleNamespace(architecture={"predictor": deepcopy(source.architecture)})
    validate_forecaster(saved, same)
    other = SimpleNamespace(architecture={"predictor": target.architecture})
    with pytest.raises(ValueError, match="architecture differs"):
        validate_forecaster(saved, other)


def test_unknown_query_mode_is_rejected():
    with pytest.raises(ValueError, match="query_init"):
        predictor(query_init="last_frame")


def test_history_query_recipe_changes_only_query_mode_and_output(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    baseline = load_config("configs/event_no_align_beta01.yaml")
    changed = load_config("configs/event_no_align_beta01_history_query.yaml")
    expected = deepcopy(baseline)
    expected["model"]["predictor"]["query_init"] = "history"
    expected["output_dir"] = str(tmp_path / "outputs/v31_m1_beta01_history_query")
    assert changed == expected
    for suffix, split in (("", "val"), ("_test", "test")):
        evaluation = load_config(f"configs/evaluate_m1_beta01_history_query{suffix}.yaml")
        assert evaluation["model"]["predictor"]["query_init"] == "history"
        assert evaluation["model"]["predictor_checkpoint"] == str(
            tmp_path / "outputs/v31_m1_beta01_history_query/checkpoints/best.ckpt")
        assert evaluation["model"]["detector_checkpoint"] == str(
            tmp_path / "outputs/v31_detector/checkpoints/best.ckpt")
        assert evaluation["evaluation"]["split"] == split
        for key in ("manifest", "max_samples", "horizon_steps", "event_mode", "subset"):
            assert evaluation["evaluation"][key] == baseline["evaluation"][key]

"""Keep RGB-gating ablations matched to M1 and separate evaluation outputs."""

from copy import deepcopy
from pathlib import Path

import pytest

from foresight.config import load_config


@pytest.mark.parametrize('suffix', ['', '_8gpu'])
def test_gate_recipe_changes_only_conditioning_and_output(tmp_path, monkeypatch, suffix):
    monkeypatch.setenv('Work', str(tmp_path))
    baseline = load_config(f'configs/event_no_align_beta01{suffix}.yaml')
    gated = load_config(f'configs/event_no_align_rgb_gate{suffix}.yaml')
    compared = deepcopy(gated)
    assert compared['model']['predictor'].pop('event_conditioning') == 'rgb_gate'
    assert compared['model']['predictor'].pop('event_conditioning_dim') == 128
    assert compared.pop('output_dir') != baseline.pop('output_dir')
    assert compared == baseline
    assert gated['optimization']['smooth_l1_beta'] == 0.1
    assert gated['optimization']['align_weight'] == 0
    assert all(gated['model'][key] is None for key in
               ('predictor_checkpoint', 'rgb_checkpoint', 'detector_checkpoint'))


def test_gate_evaluations_share_checkpoint_and_sample_protocol(tmp_path, monkeypatch):
    monkeypatch.setenv('Work', str(tmp_path))
    outputs = set()
    train = load_config('configs/event_no_align_rgb_gate.yaml')
    for suffix, split in (('', 'val'), ('_test', 'test')):
        for mode in ('correct', 'mismatched', 'zero', 'off'):
            intervention = '' if mode == 'correct' else f'_{mode}'
            cfg = load_config(f'configs/evaluate_m1_rgb_gate{suffix}{intervention}.yaml')
            assert cfg['model']['predictor_checkpoint'] == str(
                Path(train['output_dir']) / 'checkpoints/best.ckpt')
            assert cfg['model']['predictor'] == train['model']['predictor']
            assert cfg['model']['detector_checkpoint'] == str(
                tmp_path / 'outputs/v31_detector/checkpoints/best.ckpt')
            evaluation = cfg['evaluation']
            assert evaluation['split'] == split
            assert evaluation['event_mode'] == mode
            assert evaluation['horizon_steps'] == 1
            assert evaluation['manifest'] is None and evaluation['max_samples'] is None
            assert evaluation['subset'] == 'all' and not evaluation['persistence']
            assert evaluation['output'] not in outputs
            outputs.add(evaluation['output'])

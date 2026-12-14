"""Deterministic event interventions and subsets defined from observed tracks."""

import hashlib
import math

import numpy as np


def mismatched_donors(dataset, recipients):
    """Choose another sequence without depending on batching or worker ordering."""
    by_sequence = {}
    for index, (name, _) in enumerate(dataset.windows):
        by_sequence.setdefault(name, []).append(index)
    if len(by_sequence) < 2:
        raise ValueError("mismatched requires at least two sequences in the donor inventory")
    result = {}
    for sample_id in recipients:
        source = sample_id.rsplit(":", 1)[0]
        choices = sorted(name for name in by_sequence if name != source)
        digest = hashlib.sha256(sample_id.encode()).digest()
        sequence = choices[int.from_bytes(digest[:8], "little") % len(choices)]
        indices = by_sequence[sequence]
        result[sample_id] = indices[int.from_bytes(digest[8:16], "little") % len(indices)]
    return result


def motion_scores(dataset, limit=None):
    """Both scores in px/s, using only the last three observed frames."""
    scores = {}
    for name, end in dataset.windows[:limit]:
        reader = dataset._reader(name)
        tracks = [reader.read_tracks(i) for i in (end-2, end-1, end)]
        maps = [{int(row["track_id"]): np.array([row["x"]+row["w"]/2, row["y"]+row["h"]/2], dtype=float)
                 for row in frame} for frame in tracks]
        common = maps[0].keys() & maps[1].keys() & maps[2].keys()
        times = dataset.timestamps[name][end-2:end+1].astype(np.float64) / 1e6
        speed = change = 0.0
        for track in common:
            first = (maps[1][track]-maps[0][track])/(times[1]-times[0])
            second = (maps[2][track]-maps[1][track])/(times[2]-times[1])
            speed = max(speed, float(np.linalg.norm(second)))
            change = max(change, float(np.linalg.norm(second - first)))
        scores[f"{name}:{end}"] = dict(high_motion=speed, nonuniform=change, tracks=len(common))
    return scores


def rank_motion(scores, kind, fraction):
    ranked = sorted(scores, key=lambda sid: (-scores[sid][kind], sid))
    count = max(1, math.ceil(len(ranked)*fraction))
    selected = set(ranked[:count])
    return [sid for sid in scores if sid in selected]


def motion_subset(dataset, kind, fraction=0.2):
    if kind not in ("high_motion", "nonuniform") or not 0 < fraction <= 1:
        raise ValueError("Invalid subset or top fraction")
    return rank_motion(motion_scores(dataset), kind, fraction)

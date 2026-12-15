"""Deterministic legacy LSTM input contract and independent track-safety gates.

Inputs and outputs are REP-103 base_link (x forward, y left). The original
model expects (x right, y forward, blue flag, yellow flag), while its output
has two columns (x right, y forward). This module does not infer cone truth.
"""
from dataclasses import dataclass
import math

BLUE, YELLOW = 0, 1


@dataclass(frozen=True)
class Limits:
    min_probability: float = 0.35
    min_radius_m: float = 0.5
    max_radius_m: float = 15.0
    max_view_angle_rad: float = math.pi / 3



def _finite(*values):
    return all(math.isfinite(float(value)) for value in values)


def prepare_cones(observations, cfg=Limits(), *, colorless=False):
    """Return ten input rows and independent, unpadded observations.

    Each observation is (forward, left, class, probability). Orange classes
    (2/3) and unknown classes are ignored, never remapped to blue or yellow.
    """
    if cfg.max_radius_m <= cfg.min_radius_m or cfg.max_view_angle_rad <= 0:
        return None, (), "invalid_config"
    valid = []
    for x, y, kind, probability in observations[:2048]:
        if kind not in (BLUE, YELLOW) or not _finite(x, y, probability):
            continue
        if probability < cfg.min_probability:
            continue
        d = math.hypot(x, y)
        if not (cfg.min_radius_m <= d <= cfg.max_radius_m and x > 0.0):
            continue
        if abs(math.atan2(-y, x)) > cfg.max_view_angle_rad:
            continue
        valid.append((d, float(x), float(y), int(kind), float(probability)))

    # Stable sort includes type and position to avoid order-dependent tensors.
    valid.sort(key=lambda c: (c[0], c[3], c[1], c[2]))
    unique = []
    for candidate in valid:
        if any(
            candidate[3] == other[3]
            and math.hypot(candidate[1] - other[1], candidate[2] - other[2]) < 0.15
            for other in unique
        ):
            continue
        unique.append(candidate)
        if len(unique) == 10:
            break

    if sum(c[3] == BLUE for c in unique) < 2 or sum(c[3] == YELLOW for c in unique) < 2:
        return None, tuple((c[1], c[2], c[3], c[4]) for c in unique), "need_two_cones_each_side"

    if colorless:
        rows = [(-c[2], c[1]) for c in unique]
        rows.extend([(0.0, 0.0)] * (10 - len(rows)))
    else:
        rows = [
            (-c[2], c[1], float(c[3] == BLUE), float(c[3] == YELLOW))
            for c in unique
        ]
        rows.extend([(0.0, 0.0, 0.0, 0.0)] * (10 - len(rows)))
    return tuple(rows), tuple((c[1], c[2], c[3], c[4]) for c in unique), "ok"



def raw_prediction_points(raw):
    """Convert all 15 finite model waypoints to ROS XY for diagnostics only."""
    try:
        if len(raw) != 15 or any(len(p) != 2 for p in raw):
            return ()
        points = tuple((float(p[1]), -float(p[0])) for p in raw)
    except (TypeError, ValueError, IndexError):
        return ()
    if any(not _finite(x, y) for x, y in points):
        return ()
    return points



"""Persistent global path manager, smoothing spline resampler, and validator.

Implements the local-to-global persistent path algorithm:
1. Confidence-weighted blend gain: alpha = alpha_base * lstm_conf * pose_conf.
2. Arc-length and heading-aware matching in the active buffer (prevents
   cross-matching on hairpins/chicanes and out-of-order point insertion).
3. Lateral-only normal blending inside the match gate; out-of-gate points
   inside the buffer range are dropped; points beyond the tail extend it.
4. Freezing of passed waypoints behind the observation-time vehicle pose.
5. Smoothing B-spline refit over a short frozen overlap + active tail,
   resampled at uniform arc-length spacing for MPCC.
6. Hard validation checks + hysteresis fallback ladder.
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.interpolate import splev, splprep
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - fallback when scipy is absent
    _HAS_SCIPY = False

Point2 = Tuple[float, float]


@dataclass(frozen=True)
class PathManagerConfig:
    alpha_base: float = 0.3
    gate_distance_m: float = 0.65
    max_match_angle_rad: float = math.pi / 3
    max_start_search_m: float = 12.0
    max_extension_step_m: float = 3.0
    max_extension_bend_rad: float = 1.65
    max_bend_rad: float = 1.15
    sample_spacing_m: float = 0.5
    spline_smoothing: float = 0.015
    frozen_overlap_points: int = 6
    freeze_behind_m: float = 0.0
    anchor_behind_m: float = 0.5
    min_waypoints_for_mpc: int = 4
    max_path_jump_m: float = 0.85
    max_consecutive_failures: int = 5
    recovery_good_frames: int = 3
    enable_loop_closure: bool = True
    min_loop_distance_m: float = 25.0
    loop_closure_radius_m: float = 2.5


@dataclass
class PathUpdateResult:
    points: Tuple[Point2, ...]
    valid: bool
    reason: str
    fallback_level: int  # 0 = normal, 1 = cached path, 2 = single-frame fallback, 3 = empty
    matched_count: int
    dropped_in_gate: int
    extended_count: int
    frozen_count: int
    active_count: int
    effective_alpha: float
    pose_confidence: float
    lstm_confidence: float
    loop_closed: bool
    soft_warnings: Tuple[str, ...]


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _deduplicate_polyline(points: Sequence[Point2], min_step: float = 0.05) -> List[Point2]:
    cleaned: List[Point2] = []
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        pt = (float(x), float(y))
        if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) >= min_step:
            cleaned.append(pt)
    return cleaned


def _cumulative_arc_length(points: Sequence[Point2]) -> np.ndarray:
    if len(points) == 0:
        return np.zeros(0, dtype=np.float64)
    arr = np.asarray(points, dtype=np.float64)
    if len(arr) == 1:
        return np.zeros(1, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate(([0.0], np.cumsum(seg_lens)))


def _polyline_tangents(
    points: Sequence[Point2],
    prev_anchor: Optional[Point2] = None,
) -> List[Tuple[float, float]]:
    n = len(points)
    if n == 0:
        return []
    if n == 1:
        if prev_anchor is not None:
            dx = points[0][0] - prev_anchor[0]
            dy = points[0][1] - prev_anchor[1]
            norm = math.hypot(dx, dy)
            if norm > 1e-6:
                return [(dx / norm, dy / norm)]
        return [(1.0, 0.0)]

    tangents: List[Tuple[float, float]] = []
    for i in range(n):
        if i == 0:
            p0 = prev_anchor if prev_anchor is not None else points[0]
            p1 = points[1]
        elif i == n - 1:
            p0 = points[n - 2]
            p1 = points[n - 1]
        else:
            p0 = points[i - 1]
            p1 = points[i + 1]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        norm = math.hypot(dx, dy)
        if norm <= 1e-9:
            tangents.append(tangents[-1] if tangents else (1.0, 0.0))
        else:
            tangents.append((dx / norm, dy / norm))
    return tangents


def _project_point_to_segment(
    pt: Point2,
    a: Point2,
    b: Point2,
) -> Tuple[float, float, float]:
    """Return (t in [0, 1], signed_lateral_left, distance)."""
    vx = b[0] - a[0]
    vy = b[1] - a[1]
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-12:
        dist = math.hypot(pt[0] - a[0], pt[1] - a[1])
        return 0.0, dist, dist
    seg_len = math.sqrt(seg_len_sq)
    wx = pt[0] - a[0]
    wy = pt[1] - a[1]
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
    proj_x = a[0] + t * vx
    proj_y = a[1] + t * vy
    dx = pt[0] - proj_x
    dy = pt[1] - proj_y
    dist = math.hypot(dx, dy)
    # Cross product (v x (pt - a)) / |v| gives signed left offset.
    signed_lat = (vx * wy - vy * wx) / seg_len
    return t, signed_lat, dist


def resample_polyline_equal(points: Sequence[Point2], spacing: float) -> List[Point2]:
    """Resample a polyline at uniform arc-length spacing."""
    cleaned = _deduplicate_polyline(points, min_step=0.02)
    if len(cleaned) <= 1 or spacing <= 0.0:
        return cleaned
    s = _cumulative_arc_length(cleaned)
    total = float(s[-1])
    if total < spacing * 0.5:
        return cleaned
    arr = np.asarray(cleaned, dtype=np.float64)
    sample_s = np.arange(0.0, total, spacing)
    if len(sample_s) == 0 or (total - sample_s[-1]) > 0.35 * spacing:
        sample_s = np.append(sample_s, total)
    xs = np.interp(sample_s, s, arr[:, 0])
    ys = np.interp(sample_s, s, arr[:, 1])
    return [(float(x), float(y)) for x, y in zip(xs, ys)]


def smooth_and_resample(
    frozen_tail: Sequence[Point2],
    active: Sequence[Point2],
    spacing: float,
    smoothing: float,
) -> List[Point2]:
    """Smooth the unfrozen tail anchored onto frozen_tail and resample evenly."""
    active_clean = _deduplicate_polyline(active, min_step=0.04)
    if len(active_clean) < 2:
        return list(active_clean)

    overlap = _deduplicate_polyline(frozen_tail, min_step=0.04)
    combined = overlap + active_clean
    combined = _deduplicate_polyline(combined, min_step=0.04)
    if len(combined) < 4:
        return resample_polyline_equal(active_clean, spacing)

    anchor = overlap[-1] if overlap else None
    arr = np.asarray(combined, dtype=np.float64)

    if _HAS_SCIPY:
        try:
            k = min(3, len(arr) - 1)
            weights = np.ones(len(arr), dtype=np.float64)
            if overlap:
                weights[: len(overlap)] = 4.0
            s_val = max(0.0, float(smoothing) * len(active_clean))
            tck, u = splprep([arr[:, 0], arr[:, 1]], w=weights, k=k, s=s_val)
            dense_count = max(120, len(arr) * 16)
            u_dense = np.linspace(0.0, 1.0, dense_count)
            x_dense, y_dense = splev(u_dense, tck)
            dense = list(zip(x_dense.tolist(), y_dense.tolist()))
        except Exception:
            dense = combined
    else:
        dense = combined

    if anchor is not None and len(dense) >= 2:
        # Start resampling cleanly from frozen_tail[-1] forward so the join
        # between frozen_path and active_path has no gap or jump.
        dists = [math.hypot(p[0] - anchor[0], p[1] - anchor[1]) for p in dense]
        start_idx = int(np.argmin(dists))
        next_idx = start_idx + 1
        if len(dense) >= 2:
            p_prev = dense[max(0, start_idx - 1)]
            p_next = dense[min(len(dense) - 1, start_idx + 1)]
            tx = p_next[0] - p_prev[0]
            ty = p_next[1] - p_prev[1]
            t_norm = math.hypot(tx, ty)
            while next_idx < len(dense):
                dx = dense[next_idx][0] - anchor[0]
                dy = dense[next_idx][1] - anchor[1]
                step = math.hypot(dx, dy)
                if step >= 0.05 and (t_norm <= 1e-6 or (dx * tx + dy * ty) > 0.03 * t_norm):
                    break
                next_idx += 1
        tail_from_anchor = [anchor] + dense[next_idx:]
        resampled = resample_polyline_equal(tail_from_anchor, spacing)
        return resampled[1:] if len(resampled) > 1 else active_clean

    return resample_polyline_equal(dense, spacing)


def compute_pose_confidence(covariance: Sequence[float]) -> float:
    """Derive scalar pose confidence in [0.1, 1.0] from Odometry covariance."""
    if len(covariance) < 36:
        return 1.0
    variances = [max(0.0, float(covariance[idx])) for idx in (0, 7, 35)]
    if not any(v > 0.0 for v in variances):
        return 1.0
    sigma = math.sqrt(sum(variances))
    if not math.isfinite(sigma):
        return 0.1
    return max(0.1, min(1.0, math.exp(-0.5 * sigma)))


class PersistentPathManager:
    """Maintains a frozen + active global persistent path in the map frame."""

    def __init__(self, cfg: Optional[PathManagerConfig] = None):
        self.cfg = cfg or PathManagerConfig()
        self.frozen_path: List[Point2] = []
        self.active_path: List[Point2] = []
        self.last_published_path: Tuple[Point2, ...] = ()
        self.last_valid_stamp_ns: int = 0
        self.consecutive_failures: int = 0
        self.consecutive_good: int = 0
        self.blending_paused: bool = False
        self.loop_closed: bool = False

    def reset(self) -> None:
        self.frozen_path.clear()
        self.active_path.clear()
        self.last_published_path = ()
        self.last_valid_stamp_ns = 0
        self.consecutive_failures = 0
        self.consecutive_good = 0
        self.blending_paused = False
        self.loop_closed = False

    def freeze_behind_car(
        self,
        car_x: float,
        car_y: float,
        car_yaw: float,
    ) -> None:
        """Move active waypoints behind the vehicle into frozen_path."""
        cos_y = math.cos(car_yaw)
        sin_y = math.sin(car_yaw)
        while len(self.active_path) > 2:
            pt = self.active_path[0]
            dx = pt[0] - car_x
            dy = pt[1] - car_y
            forward = dx * cos_y + dy * sin_y
            if forward < -self.cfg.freeze_behind_m:
                self.frozen_path.append(self.active_path.pop(0))
            else:
                break

    def _initialize_from_prediction(
        self,
        new_points: List[Point2],
        car_x: float,
        car_y: float,
        car_yaw: float,
    ) -> None:
        """Initialize the path on frame 1, anchoring under the vehicle pose."""
        cos_y = math.cos(car_yaw)
        sin_y = math.sin(car_yaw)
        seeded: List[Point2] = []
        first = new_points[0]
        dx = first[0] - car_x
        dy = first[1] - car_y
        dist_to_first = math.hypot(dx, dy)
        forward_first = dx * cos_y + dy * sin_y
        lateral_first = -dx * sin_y + dy * cos_y

        if (
            self.cfg.anchor_behind_m > 0.0
            and forward_first >= 0.0
            and abs(lateral_first) < 2.0
        ):
            seeded.append((
                car_x - self.cfg.anchor_behind_m * cos_y,
                car_y - self.cfg.anchor_behind_m * sin_y,
            ))
            if dist_to_first > 0.3:
                seeded.append((car_x, car_y))

        seeded.extend(new_points)
        smoothed = smooth_and_resample(
            (),
            seeded,
            self.cfg.sample_spacing_m,
            self.cfg.spline_smoothing,
        )
        self.active_path = smoothed if len(smoothed) >= 2 else resample_polyline_equal(
            seeded, self.cfg.sample_spacing_m
        )
        self.freeze_behind_car(car_x, car_y, car_yaw)

    def _blend_and_extend(
        self,
        new_points: List[Point2],
        effective_alpha: float,
    ) -> Tuple[int, int, int]:
        """Match along arc-length & heading, blend laterally, extend tail."""
        active = self.active_path
        if len(active) < 2 or len(new_points) < 2:
            return 0, 0, 0

        s_active = _cumulative_arc_length(active)
        prev_anchor = self.frozen_path[-1] if self.frozen_path else None
        active_tangents = _polyline_tangents(active, prev_anchor=prev_anchor)
        new_tangents = _polyline_tangents(new_points)
        min_cos_angle = math.cos(self.cfg.max_match_angle_rad)

        # Find starting segment on active_path near the beginning of the buffer.
        matched_samples: List[Tuple[float, float]] = []
        dropped = 0
        seg_cursor = 0
        s_prev = -1e9
        last_matched_j = -1

        for j, pt in enumerate(new_points):
            u_tan = new_tangents[j]
            best_seg = None
            best_score = float("inf")
            best_lat = 0.0
            best_s = 0.0

            search_start = seg_cursor
            for i in range(search_start, len(active) - 1):
                if not matched_samples and s_active[i] > self.cfg.max_start_search_m:
                    break
                if matched_samples and (s_active[i] - s_prev) > 4.5:
                    break

                t_seg, signed_lat, dist = _project_point_to_segment(pt, active[i], active[i + 1])
                s_proj = float(s_active[i] + t_seg * (s_active[i + 1] - s_active[i]))

                # Heading alignment check prevents hairpin / chicane cross-matching.
                t_vec = active_tangents[i]
                cos_align = t_vec[0] * u_tan[0] + t_vec[1] * u_tan[1]
                if cos_align < min_cos_angle:
                    continue

                if s_proj < s_prev - 0.15:
                    continue

                if dist < best_score:
                    best_score = dist
                    best_seg = i
                    best_lat = signed_lat
                    best_s = s_proj

            if best_seg is None:
                continue

            # Check whether this point lies beyond the end of active_path.
            at_tail = best_seg == len(active) - 2 and best_s >= float(s_active[-1]) - 0.05
            if at_tail and best_score > self.cfg.gate_distance_m:
                # Reached past buffer end; extension loop below handles j..end.
                break

            if best_score <= self.cfg.gate_distance_m:
                matched_samples.append((best_s, best_lat))
                seg_cursor = best_seg
                s_prev = best_s
                last_matched_j = j
            else:
                # Point lies inside buffer longitudinal span but outside gate.
                dropped += 1
                last_matched_j = j

        # Apply lateral-only normal shift across the matched arc-length span.
        if effective_alpha > 0.0 and len(matched_samples) >= 2:
            ms_s = np.asarray([m[0] for m in matched_samples], dtype=np.float64)
            ms_lat = np.asarray([m[1] for m in matched_samples], dtype=np.float64)
            # Ensure strictly non-decreasing s for np.interp.
            for idx in range(1, len(ms_s)):
                if ms_s[idx] <= ms_s[idx - 1]:
                    ms_s[idx] = ms_s[idx - 1] + 1e-4

            s_min, s_max = float(ms_s[0]), float(ms_s[-1])
            updated_active = list(active)
            for k in range(len(active)):
                sk = float(s_active[k])
                if s_min - 1e-6 <= sk <= s_max + 1e-6:
                    d_lat = float(np.interp(sk, ms_s, ms_lat))
                    tx, ty = active_tangents[k]
                    nx, ny = -ty, tx
                    shift = effective_alpha * d_lat
                    updated_active[k] = (
                        active[k][0] + shift * nx,
                        active[k][1] + shift * ny,
                    )
            self.active_path = updated_active
        elif effective_alpha > 0.0 and len(matched_samples) == 1:
            s_target, d_lat = matched_samples[0]
            k = int(np.argmin(np.abs(s_active - s_target)))
            tx, ty = active_tangents[k]
            nx, ny = -ty, tx
            shift = effective_alpha * d_lat
            self.active_path[k] = (
                active[k][0] + shift * nx,
                active[k][1] + shift * ny,
            )

        # Extend past the tail only when new predictions advance smoothly ahead.
        extended = 0
        if matched_samples and last_matched_j + 1 < len(new_points):
            for pt in new_points[last_matched_j + 1 :]:
                tail = self.active_path[-1]
                prev = self.active_path[-2] if len(self.active_path) >= 2 else tail
                t_dx = tail[0] - prev[0]
                t_dy = tail[1] - prev[1]
                t_len = math.hypot(t_dx, t_dy)
                if t_len <= 1e-6:
                    break
                tx, ty = t_dx / t_len, t_dy / t_len

                dx = pt[0] - tail[0]
                dy = pt[1] - tail[1]
                step = math.hypot(dx, dy)
                if step < 0.05:
                    continue
                if step > self.cfg.max_extension_step_m:
                    break
                forward_proj = dx * tx + dy * ty
                if forward_proj <= 0.05:
                    continue
                bend = abs(_wrap_angle(math.atan2(dy, dx) - math.atan2(ty, tx)))
                if bend > self.cfg.max_extension_bend_rad:
                    break
                self.active_path.append((float(pt[0]), float(pt[1])))
                extended += 1

        return len(matched_samples), dropped, extended

    def _validate_candidate(
        self,
        frozen: Sequence[Point2],
        active: Sequence[Point2],
        prev_frozen_len: int,
        stamp_ns: int,
        slam_correction: bool,
    ) -> Tuple[bool, str]:
        if stamp_ns > 0 and self.last_valid_stamp_ns > 0 and stamp_ns <= self.last_valid_stamp_ns:
            return False, "non_monotonic_stamp"

        combined = list(frozen) + list(active)
        if len(combined) < self.cfg.min_waypoints_for_mpc:
            return False, "too_few_waypoints"

        for x, y in combined:
            if not (math.isfinite(x) and math.isfinite(y)):
                return False, "nonfinite_waypoint"

        # Strictly increasing arc length + bounded step / bend checks.
        max_step = max(1.5, self.cfg.sample_spacing_m * 2.8)
        prev_heading = None
        for idx, (a, b) in enumerate(zip(combined, combined[1:])):
            dx = b[0] - a[0]
            dy = b[1] - a[1]
            step = math.hypot(dx, dy)
            if step < 0.03:
                return False, "duplicate_or_zero_step"
            # Check active segment and frozen-to-active join spacing.
            if idx >= max(0, len(frozen) - 1) and step > max_step:
                return False, "discontinuous_spacing"
            heading = math.atan2(dy, dx)
            if prev_heading is not None:
                bend = abs(_wrap_angle(heading - prev_heading))
                if bend > self.cfg.max_bend_rad:
                    return False, "sharp_kink"
            prev_heading = heading

        # Jump check against previously published path at overlapping indices.
        if self.last_published_path and not slam_correction:
            fixed_overlap = min(prev_frozen_len, len(frozen), len(self.last_published_path))
            for k in range(fixed_overlap):
                if math.dist(combined[k], self.last_published_path[k]) > 0.05:
                    return False, "frozen_part_shifted"

            # Check newly frozen + active points against previous published path.
            check_start = fixed_overlap
            check_end = min(len(combined), len(self.last_published_path))
            if check_end > check_start:
                prev_arr = np.asarray(self.last_published_path, dtype=np.float64)
                for k in range(check_start, check_end):
                    dists = np.hypot(prev_arr[:, 0] - combined[k][0], prev_arr[:, 1] - combined[k][1])
                    if float(np.min(dists)) > self.cfg.max_path_jump_m:
                        return False, "excessive_path_jump"

        return True, "ok"

    def _try_loop_closure(self, car_x: float, car_y: float, car_yaw: float) -> bool:
        """Close the global path into a smooth periodic loop when lap 1 finishes."""
        if not self.cfg.enable_loop_closure or self.loop_closed:
            return False
        if len(self.frozen_path) < 16:
            return False

        s_frozen = _cumulative_arc_length(self.frozen_path)
        if float(s_frozen[-1]) < self.cfg.min_loop_distance_m:
            return False

        start_pt = self.frozen_path[0]
        if math.hypot(car_x - start_pt[0], car_y - start_pt[1]) > self.cfg.loop_closure_radius_m:
            return False

        if len(self.frozen_path) >= 2:
            start_yaw = math.atan2(
                self.frozen_path[1][1] - start_pt[1],
                self.frozen_path[1][0] - start_pt[0],
            )
            if abs(_wrap_angle(car_yaw - start_yaw)) > math.pi / 3:
                return False

        loop_pts = _deduplicate_polyline(self.frozen_path, min_step=0.05)
        if len(loop_pts) < 8:
            return False

        arr = np.asarray(loop_pts, dtype=np.float64)
        if _HAS_SCIPY:
            try:
                closed_arr = np.vstack([arr, arr[0]])
                tck, _ = splprep(
                    [closed_arr[:, 0], closed_arr[:, 1]],
                    s=self.cfg.spline_smoothing * len(arr),
                    k=3,
                    per=True,
                )
                dense_u = np.linspace(0.0, 1.0, max(200, len(arr) * 10), endpoint=False)
                xd, yd = splev(dense_u, tck)
                closed_dense = list(zip(xd.tolist(), yd.tolist())) + [(float(xd[0]), float(yd[0]))]
                resampled = resample_polyline_equal(closed_dense, self.cfg.sample_spacing_m)
                if len(resampled) >= self.cfg.min_waypoints_for_mpc:
                    self.frozen_path = resampled[:-1]
                    self.active_path = [resampled[-1]]
                    self.loop_closed = True
                    return True
            except Exception:
                return False
        return False

    def apply_slam_shift(self, dx: float, dy: float) -> None:
        """Apply a map-correction offset smoothly to stored path points."""
        self.frozen_path = [(p[0] + dx, p[1] + dy) for p in self.frozen_path]
        self.active_path = [(p[0] + dx, p[1] + dy) for p in self.active_path]

    def update(
        self,
        new_global_points: Sequence[Point2],
        car_x: float,
        car_y: float,
        car_yaw: float,
        stamp_ns: int,
        *,
        pose_confidence: float = 1.0,
        lstm_confidence: float = 1.0,
        slam_correction: bool = False,
    ) -> PathUpdateResult:
        """Update the persistent global path and run validator + fallback."""
        soft_warnings: List[str] = []
        pose_conf = max(0.0, min(1.0, float(pose_confidence)))
        lstm_conf = max(0.0, min(1.0, float(lstm_confidence)))
        if pose_conf < 0.5:
            soft_warnings.append("low_pose_confidence")
        if lstm_conf < 0.5:
            soft_warnings.append("low_lstm_confidence")

        if self.loop_closed and self.last_published_path:
            return PathUpdateResult(
                points=self.last_published_path,
                valid=True,
                reason="loop_closed",
                fallback_level=0,
                matched_count=0,
                dropped_in_gate=0,
                extended_count=0,
                frozen_count=len(self.frozen_path),
                active_count=len(self.active_path),
                effective_alpha=0.0,
                pose_confidence=pose_conf,
                lstm_confidence=lstm_conf,
                loop_closed=True,
                soft_warnings=tuple(soft_warnings),
            )

        cleaned_new = _deduplicate_polyline(new_global_points, min_step=0.05)
        if len(cleaned_new) < 2:
            return self._handle_failure(
                "empty_or_short_prediction",
                cleaned_new,
                car_x,
                car_y,
                car_yaw,
                pose_conf,
                lstm_conf,
                soft_warnings,
            )

        snapshot_frozen = list(self.frozen_path)
        snapshot_active = list(self.active_path)

        effective_alpha = 0.0 if self.blending_paused else (
            self.cfg.alpha_base * pose_conf * lstm_conf
        )

        matched = 0
        dropped = 0
        extended = 0

        if not self.active_path and not self.frozen_path:
            self._initialize_from_prediction(cleaned_new, car_x, car_y, car_yaw)
            matched = len(cleaned_new)
        else:
            matched, dropped, extended = self._blend_and_extend(
                cleaned_new, effective_alpha
            )
            if matched == 0 and extended == 0:
                if self.consecutive_failures >= self.cfg.max_consecutive_failures:
                    # Recover after an extended outage by re-anchoring active_path.
                    self.frozen_path.clear()
                    self.active_path.clear()
                    self.last_published_path = ()
                    self.blending_paused = False
                    self._initialize_from_prediction(cleaned_new, car_x, car_y, car_yaw)
                    matched = len(cleaned_new)
                else:
                    self.frozen_path = snapshot_frozen
                    self.active_path = snapshot_active
                    return self._handle_failure(
                        "no_buffer_overlap",
                        cleaned_new,
                        car_x,
                        car_y,
                        car_yaw,
                        pose_conf,
                        lstm_conf,
                        soft_warnings,
                    )
            else:
                # Smooth the unfrozen tail + short overlap with frozen_path,
                # keeping frozen_path itself fixed.
                overlap = self.frozen_path[-self.cfg.frozen_overlap_points :]
                self.active_path = smooth_and_resample(
                    overlap,
                    self.active_path,
                    self.cfg.sample_spacing_m,
                    self.cfg.spline_smoothing,
                )
                self.freeze_behind_car(car_x, car_y, car_yaw)

        ok, reason = self._validate_candidate(
            self.frozen_path,
            self.active_path,
            len(snapshot_frozen),
            stamp_ns,
            slam_correction,
        )
        if not ok:
            self.frozen_path = snapshot_frozen
            self.active_path = snapshot_active
            return self._handle_failure(
                reason,
                cleaned_new,
                car_x,
                car_y,
                car_yaw,
                pose_conf,
                lstm_conf,
                soft_warnings,
            )

        # Valid candidate accepted.
        self.consecutive_failures = 0
        self.consecutive_good += 1
        if self.blending_paused and self.consecutive_good >= self.cfg.recovery_good_frames:
            self.blending_paused = False

        closed_now = self._try_loop_closure(car_x, car_y, car_yaw)

        self.last_valid_stamp_ns = stamp_ns or self.last_valid_stamp_ns
        published = tuple(self.frozen_path + self.active_path)
        self.last_published_path = published

        return PathUpdateResult(
            points=published,
            valid=True,
            reason="loop_closed" if closed_now else "ok",
            fallback_level=0,
            matched_count=matched,
            dropped_in_gate=dropped,
            extended_count=extended,
            frozen_count=len(self.frozen_path),
            active_count=len(self.active_path),
            effective_alpha=effective_alpha,
            pose_confidence=pose_conf,
            lstm_confidence=lstm_conf,
            loop_closed=self.loop_closed,
            soft_warnings=tuple(soft_warnings),
        )

    def _handle_failure(
        self,
        reason: str,
        cleaned_new: List[Point2],
        car_x: float,
        car_y: float,
        car_yaw: float,
        pose_conf: float,
        lstm_conf: float,
        soft_warnings: List[str],
    ) -> PathUpdateResult:
        self.consecutive_good = 0
        self.consecutive_failures += 1
        self.blending_paused = True
        soft_warnings.append(f"validator_rejected:{reason}")

        # Fallback level 1: keep publishing previous validated global path.
        if (
            self.consecutive_failures < self.cfg.max_consecutive_failures
            and len(self.last_published_path) >= self.cfg.min_waypoints_for_mpc
        ):
            return PathUpdateResult(
                points=self.last_published_path,
                valid=True,
                reason=f"fallback_cached:{reason}",
                fallback_level=1,
                matched_count=0,
                dropped_in_gate=0,
                extended_count=0,
                frozen_count=len(self.frozen_path),
                active_count=len(self.active_path),
                effective_alpha=0.0,
                pose_confidence=pose_conf,
                lstm_confidence=lstm_conf,
                loop_closed=self.loop_closed,
                soft_warnings=tuple(soft_warnings),
            )

        # Fallback level 2: if consecutive failures persisted, try single-frame
        # resampled map prediction if it has enough valid points for MPC.
        if len(cleaned_new) >= 2:
            cos_y = math.cos(car_yaw)
            sin_y = math.sin(car_yaw)
            anchored = [
                (car_x - self.cfg.anchor_behind_m * cos_y, car_y - self.cfg.anchor_behind_m * sin_y),
                (car_x, car_y),
            ] + cleaned_new
            resampled = resample_polyline_equal(anchored, self.cfg.sample_spacing_m)
            if len(resampled) >= self.cfg.min_waypoints_for_mpc:
                return PathUpdateResult(
                    points=tuple(resampled),
                    valid=True,
                    reason=f"fallback_single_frame:{reason}",
                    fallback_level=2,
                    matched_count=0,
                    dropped_in_gate=0,
                    extended_count=0,
                    frozen_count=len(self.frozen_path),
                    active_count=len(self.active_path),
                    effective_alpha=0.0,
                    pose_confidence=pose_conf,
                    lstm_confidence=lstm_conf,
                    loop_closed=self.loop_closed,
                    soft_warnings=tuple(soft_warnings),
                )

        # Fallback level 3: no safe path available.
        return PathUpdateResult(
            points=(),
            valid=False,
            reason=f"invalid:{reason}",
            fallback_level=3,
            matched_count=0,
            dropped_in_gate=0,
            extended_count=0,
            frozen_count=len(self.frozen_path),
            active_count=len(self.active_path),
            effective_alpha=0.0,
            pose_confidence=pose_conf,
            lstm_confidence=lstm_conf,
            loop_closed=self.loop_closed,
            soft_warnings=tuple(soft_warnings),
        )

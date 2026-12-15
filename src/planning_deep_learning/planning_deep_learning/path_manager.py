
"""Persistent global path manager.

Keeps the original LSTM waypoint spacing.
Matches new predictions to the existing path in order, using arc length
and heading to avoid matching the wrong section on sharp turns.

Overlapping points are blended with a fixed alpha of 0.3.
New points beyond the existing path are appended.
Points behind the vehicle are frozen.
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple


Point2 = Tuple[float, float]


@dataclass
class PathUpdateResult:
    points: Tuple[Point2, ...]
    reason: str


@dataclass
class PathManagerConfig:
    alpha: float = 0.3

    # Matching settings, not track-boundary validation.
    match_distance_m: float = 0.65
    max_match_angle_rad: float = math.pi / 3
    max_start_search_m: float = 12.0

    # Prevent a single bad prediction from creating a huge path jump.
    max_extension_step_m: float = 3.0

    # Points this far behind the vehicle can be frozen.
    freeze_behind_m: float = 0.0


def _distance(a: Point2, b: Point2) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _arc_lengths(points: List[Point2]) -> List[float]:
    """Distance along the path from its first point."""
    if not points:
        return []

    lengths = [0.0]

    for i in range(1, len(points)):
        lengths.append(lengths[-1] + _distance(points[i - 1], points[i]))

    return lengths


def _segment_tangent(a: Point2, b: Point2) -> Optional[Point2]:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    length = math.hypot(dx, dy)

    if length < 1e-8:
        return None

    return dx / length, dy / length


def _project_onto_segment(
    point: Point2,
    a: Point2,
    b: Point2,
    start_s: float,
) -> Optional[Tuple[float, Point2, Point2, float, float]]:
    """Project a point onto a segment.

    Returns:
        arc_length, projected_point, tangent, distance, segment_fraction
    """
    tangent = _segment_tangent(a, b)

    if tangent is None:
        return None

    dx = b[0] - a[0]
    dy = b[1] - a[1]

    length = math.hypot(dx, dy)

    fraction = (
        (point[0] - a[0]) * dx + (point[1] - a[1]) * dy
    ) / (length * length)

    fraction = max(0.0, min(1.0, fraction))

    projected = (
        a[0] + fraction * dx,
        a[1] + fraction * dy,
    )

    return (
        start_s + fraction * length,
        projected,
        tangent,
        _distance(point, projected),
        fraction,
    )


class PersistentPathManager:

    def __init__(self, config: Optional[PathManagerConfig] = None):
        self.cfg = config or PathManagerConfig()

        self.frozen_path: List[Point2] = []
        self.active_path: List[Point2] = []

    def reset(self):
        self.frozen_path.clear()
        self.active_path.clear()

    def _all_points(self) -> Tuple[Point2, ...]:
        return tuple(self.frozen_path + self.active_path)

    def _initialize(
        self,
        new_points: List[Point2],
        car_x: float,
        car_y: float,
    ):
        """Start the path at the vehicle, then add LSTM predictions."""
        self.active_path = [(car_x, car_y)]

        for point in new_points:
            if _distance(self.active_path[-1], point) > 0.01:
                self.active_path.append(point)

    def _find_car_position_on_path(
        self,
        car_x: float,
        car_y: float,
        car_yaw: float,
    ) -> Optional[float]:
        """Find the vehicle's ordered position along the active path."""
        if len(self.active_path) < 2:
            return None

        lengths = _arc_lengths(self.active_path)
        car_point = (car_x, car_y)

        best_s = None
        best_distance = float("inf")

        for i in range(len(self.active_path) - 1):
            projection = _project_onto_segment(
                car_point,
                self.active_path[i],
                self.active_path[i + 1],
                lengths[i],
            )

            if projection is None:
                continue

            s, _, tangent, distance, _ = projection

            segment_yaw = math.atan2(tangent[1], tangent[0])
            angle_error = abs(_wrap_angle(segment_yaw - car_yaw))

            if angle_error > self.cfg.max_match_angle_rad:
                continue

            if distance < best_distance:
                best_distance = distance
                best_s = s

        return best_s

    def _freeze_behind_car(
        self,
        car_x: float,
        car_y: float,
        car_yaw: float,
    ):
        """Move old path points behind the vehicle into the frozen section."""
        if len(self.active_path) < 3:
            return

        car_s = self._find_car_position_on_path(
            car_x,
            car_y,
            car_yaw,
        )

        if car_s is None:
            return

        lengths = _arc_lengths(self.active_path)
        freeze_before_s = car_s - self.cfg.freeze_behind_m

        # Keep at least two active points.
        freeze_count = 0

        for i in range(len(self.active_path) - 2):
            if lengths[i] < freeze_before_s:
                freeze_count += 1
            else:
                break

        if freeze_count:
            self.frozen_path.extend(self.active_path[:freeze_count])
            self.active_path = self.active_path[freeze_count:]

    def _match_and_blend(
        self,
        new_points: List[Point2],
        car_yaw: float,
    ) -> int:
        """Match new predictions to the active path in forward order.

        Returns the index of the last new prediction that matched.
        """
        if len(self.active_path) < 2:
            return -1

        matched_new_index = -1
        previous_match_s = 0.0

        for new_index, point in enumerate(new_points):
            lengths = _arc_lengths(self.active_path)

            best = None
            best_distance = float("inf")

            for segment_index in range(len(self.active_path) - 1):
                projection = _project_onto_segment(
                    point,
                    self.active_path[segment_index],
                    self.active_path[segment_index + 1],
                    lengths[segment_index],
                )

                if projection is None:
                    continue

                s, projected, tangent, distance, fraction = projection

                # Matching must move forward along the path.
                if s + 0.05 < previous_match_s:
                    continue

                # Do not jump far ahead from the start of the search.
                if s > previous_match_s + self.cfg.max_start_search_m:
                    continue

                segment_yaw = math.atan2(tangent[1], tangent[0])

                # Estimate the direction of this new prediction.
                if new_index + 1 < len(new_points):
                    next_point = new_points[new_index + 1]
                    new_yaw = math.atan2(
                        next_point[1] - point[1],
                        next_point[0] - point[0],
                    )
                elif new_index > 0:
                    previous_point = new_points[new_index - 1]
                    new_yaw = math.atan2(
                        point[1] - previous_point[1],
                        point[0] - previous_point[0],
                    )
                else:
                    new_yaw = car_yaw

                angle_error = abs(
                    _wrap_angle(new_yaw - segment_yaw)
                )

                if angle_error > self.cfg.max_match_angle_rad:
                    continue

                if distance > self.cfg.match_distance_m:
                    continue

                if distance < best_distance:
                    best_distance = distance
                    best = (
                        segment_index,
                        s,
                        tangent,
                        projected,
                        fraction,
                    )

            if best is None:
                continue

            segment_index, matched_s, tangent, projected, fraction = best

            # The perpendicular direction to the path segment.
            normal = (-tangent[1], tangent[0])

            # Only blend the lateral difference, not the forward position.
            lateral_error = (
                (point[0] - projected[0]) * normal[0]
                + (point[1] - projected[1]) * normal[1]
            )

            lateral_change = self.cfg.alpha * lateral_error

            # Distribute the change between the two segment endpoints.
            # This preserves the existing path's waypoint spacing.
            a_weight = 1.0 - fraction
            b_weight = fraction

            a = self.active_path[segment_index]
            b = self.active_path[segment_index + 1]

            self.active_path[segment_index] = (
                a[0] + normal[0] * lateral_change * a_weight,
                a[1] + normal[1] * lateral_change * a_weight,
            )

            self.active_path[segment_index + 1] = (
                b[0] + normal[0] * lateral_change * b_weight,
                b[1] + normal[1] * lateral_change * b_weight,
            )

            previous_match_s = matched_s
            matched_new_index = new_index

        return matched_new_index

    def _extend_path(
        self,
        new_points: List[Point2],
        start_index: int,
    ) -> int:
        """Append predictions that continue beyond the active path."""
        if not self.active_path:
            return 0

        added = 0

        for point in new_points[start_index:]:
            tail = self.active_path[-1]

            step = _distance(tail, point)

            if step < 0.05:
                continue

            # Reject implausibly large jumps, not track-boundary violations.
            if step > self.cfg.max_extension_step_m:
                break

            self.active_path.append(point)
            added += 1

        return added

    def update(
        self,
        new_global_points,
        car_x: float,
        car_y: float,
        car_yaw: float,
        stamp_ns: int = 0,
    ) -> PathUpdateResult:
        """Update the persistent path using new global LSTM predictions."""
        del stamp_ns  # Timestamp is not needed by this path manager.

        new_points = [
            (float(point[0]), float(point[1]))
            for point in new_global_points
            if math.isfinite(float(point[0]))
            and math.isfinite(float(point[1]))
        ]

        if not new_points:
            return PathUpdateResult(
                self._all_points(),
                "No valid predicted points",
            )

        if not self.active_path:
            self._initialize(new_points, car_x, car_y)

            return PathUpdateResult(
                self._all_points(),
                "Initialized path",
            )

        # First, match overlapping predictions to the existing path.
        last_matched_index = self._match_and_blend(
            new_points,
            car_yaw,
        )

        # Only predictions after the last matched point can extend the tail.
        # If nothing matched, try extending from the first prediction.
        extension_start = last_matched_index + 1

        added = self._extend_path(
            new_points,
            extension_start,
        )

        # Freeze the section that is now behind the vehicle.
        self._freeze_behind_car(
            car_x,
            car_y,
            car_yaw,
        )

        reason = (
            f"Updated path; matched through prediction {last_matched_index}, "
            f"extended by {added} points"
        )

        return PathUpdateResult(
            self._all_points(),
            reason,
        )

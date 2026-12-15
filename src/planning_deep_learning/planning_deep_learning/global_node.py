
#!/usr/bin/env python3
"""CARLA & MPCC compatible Global Persistent Deep-Learning Path Planner."""

from collections import deque
import math
import os
import sys

def _ensure_torch_runtime_env() -> None:
    """Prioritize PyTorch's bundled CUDA/cuDNN libraries."""

    candidate_sites = [
        os.path.expanduser("~/.local/lib/python3.10/site-packages"),
        "/usr/local/lib/python3.10/dist-packages",
        "/usr/local/lib/python3.10/site-packages",
        "/usr/lib/python3/dist-packages",
    ]

    torch_site = next(
        (
            p for p in candidate_sites
            if os.path.isdir(os.path.join(p, "torch"))
        ),
        None,
    )

    if not torch_site:
        return

    if os.environ.get("_ASURT_DL_TORCH_ENV") == "1":
        return

    lib_dirs = []

    # PyTorch's bundled NVIDIA CUDA libraries
    nvidia_root = os.path.join(torch_site, "nvidia")

    if os.path.isdir(nvidia_root):
        for pkg in sorted(os.listdir(nvidia_root)):
            lib_dir = os.path.join(nvidia_root, pkg, "lib")
            if os.path.isdir(lib_dir):
                lib_dirs.append(lib_dir)

    # PyTorch's own shared libraries
    torch_lib = os.path.join(torch_site, "torch", "lib")

    if os.path.isdir(torch_lib):
        lib_dirs.append(torch_lib)

    if not lib_dirs:
        return

    cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
    cur_parts = [p for p in cur_ld.split(":") if p]

    # Put PyTorch libraries first without deleting ASURT paths.
    new_parts = lib_dirs + [
        p for p in cur_parts if p not in lib_dirs
    ]

    new_ld = ":".join(new_parts)

    if new_ld != cur_ld:
        os.environ["LD_LIBRARY_PATH"] = new_ld
        os.environ["_ASURT_DL_TORCH_ENV"] = "1"

        # Restart so the dynamic loader sees the updated environment.
        os.execv(sys.executable, [sys.executable, *sys.argv])
_ensure_torch_runtime_env()
import numpy as np
import rclpy
import torch

from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time

from ament_index_python.packages import get_package_share_directory
from asurt_msgs.msg import LandmarkArray
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from tf2_ros import Buffer, TransformException, TransformListener

from planning_deep_learning import model
from planning_deep_learning.core import prepare_cones
from planning_deep_learning.path_manager import PersistentPathManager


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def transform_point(position, transform):
    """Transform a landmark into base_link XY."""
    t = transform.transform.translation
    q = transform.transform.rotation

    x, y, z = float(position.x), float(position.y), float(position.z)
    qx, qy, qz, qw = float(q.x), float(q.y), float(q.z), float(q.w)

    norm = qx * qx + qy * qy + qz * qz + qw * qw
    if not 0.98 <= norm <= 1.02:
        raise ValueError("invalid_transform_rotation")

    cx = qy * z - qz * y
    cy = qz * x - qx * z
    cz = qx * y - qy * x

    ccx = qy * cz - qz * cy
    ccy = qz * cx - qx * cz

    return (
        x + 2.0 * (qw * cx + ccx) + t.x,
        y + 2.0 * (qw * cy + ccy) + t.y,
    )


def default_model_path() -> str:
    try:
        share_dir = get_package_share_directory("planning_deep_learning")
    except Exception:
        share_dir = os.path.dirname(os.path.abspath(__file__))

    return os.path.join(
        share_dir, "Completed_Models", "best_model.pt"
    )


class GlobalPlanningDlNode(Node):

    def __init__(self, model_path_override: str = ""):
        super().__init__("global_planning_dl")

        # ---------------------------------------------------------
        # PARAMETERS
        # ---------------------------------------------------------

        self.declare_parameter(
            "model_path", model_path_override or default_model_path()
        )
        self.declare_parameter("input_source", "perception")
        self.declare_parameter("perception_topic", "/perception_landmarks")
        self.declare_parameter("global_cones_topic", "/map/global_cones")
        self.declare_parameter("odometry_topic", "/odom")
        self.declare_parameter("global_path_topic", "/planning/path")

        self.declare_parameter("max_age_s", 0.7)
        self.declare_parameter("max_pose_time_difference_s", 0.15)
        self.declare_parameter("teleport_distance_m", 8.0)
        self.declare_parameter("planning_period_s", 0.1)

        p = lambda name: self.get_parameter(name).value

        self.source = str(p("input_source"))
        if self.source not in ("perception", "map", "auto"):
            raise ValueError(
                "input_source must be perception, map, or auto"
            )

        self.max_age_ns = int(max(0.1, float(p("max_age_s"))) * 1e9)
        self.max_pose_diff_ns = int(
            max(0.02, float(p("max_pose_time_difference_s"))) * 1e9
        )
        self.teleport_distance_m = max(
            1.0, float(p("teleport_distance_m"))
        )

        # ---------------------------------------------------------
        # MODEL
        # ---------------------------------------------------------

        model_path = str(p("model_path")) or default_model_path()

        self.is_colorless = "colorless" in model_path.lower()
        self.device = torch.device("cpu")

        self.get_logger().info(
            "Initializing Global Deep Learning Planner"
        )

        self.model = model.createModel(model_path)
        self.device = next(self.model.parameters()).device

        self.get_logger().info(
            f"Model loaded: {model_path} | "
            f"colorless={self.is_colorless} | device={self.device}"
        )

        # ---------------------------------------------------------
        # STATE
        # ---------------------------------------------------------

        self.odom_history = deque(maxlen=300)

        self.last_odom_stamp_ns = 0
        self.last_odom_pos = None

        self.snapshots = {}
        self.last_cone_stamps = {}

        self.last_clock_ns = 0
        self.last_processed_cone_stamp_ns = 0

        self.input_error = None
        self.reason = "waiting_for_cones"
        self.had_global_path = False

        self.path_manager = PersistentPathManager()

        # ---------------------------------------------------------
        # TF
        # ---------------------------------------------------------

        self.tf_buffer = Buffer(cache_time=Duration(seconds=5))
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---------------------------------------------------------
        # SUBSCRIPTIONS
        # ---------------------------------------------------------

        self.create_subscription(
            Odometry,
            str(p("odometry_topic")),
            self._on_odom,
            qos_profile_sensor_data,
        )

        if self.source in ("perception", "auto"):
            self.create_subscription(
                LandmarkArray,
                str(p("perception_topic")),
                lambda msg: self._on_cones(msg, "perception"),
                10,
            )

        if self.source in ("map", "auto"):
            self.create_subscription(
                LandmarkArray,
                str(p("global_cones_topic")),
                lambda msg: self._on_cones(msg, "map"),
                10,
            )

        # ---------------------------------------------------------
        # PUBLISHER
        # ---------------------------------------------------------

        self.global_path_pub = self.create_publisher(
            Path, str(p("global_path_topic")), 10
        )

        self.create_timer(
            max(0.05, float(p("planning_period_s"))),
            self._tick,
        )

    # =============================================================
    # RESET
    # =============================================================

    def _reset(self, reason: str) -> None:
        self.get_logger().info(f"Resetting path state: {reason}")

        self.snapshots.clear()
        self.last_cone_stamps.clear()
        self.last_processed_cone_stamp_ns = 0

        self.input_error = reason
        self.reason = reason

        self.path_manager.reset()
        self.model.empty_state()

        self._clear_path()

    # =============================================================
    # ODOMETRY
    # =============================================================

    def _on_odom(self, msg: Odometry) -> None:

        frame = msg.header.frame_id.lstrip("/")
        if frame and frame != "map":
            return

        pos = msg.pose.pose.position
        q = msg.pose.pose.orientation

        x = float(pos.x)
        y = float(pos.y)

        qx = float(q.x)
        qy = float(q.y)
        qz = float(q.z)
        qw = float(q.w)

        norm = qx * qx + qy * qy + qz * qz + qw * qw

        if not (
            math.isfinite(x)
            and math.isfinite(y)
            and 0.5 <= norm <= 1.5
        ):
            return

        yaw = math.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz),
        )

        if not math.isfinite(yaw):
            return

        stamp = (
            stamp_ns(msg.header.stamp)
            or self.get_clock().now().nanoseconds
        )

        if (
            self.last_odom_stamp_ns
            and stamp < self.last_odom_stamp_ns - 100_000_000
        ):
            self.odom_history.clear()
            self._reset("odometry_rewind")

        elif (
            self.last_odom_pos is not None
            and math.hypot(
                x - self.last_odom_pos[0],
                y - self.last_odom_pos[1],
            ) > self.teleport_distance_m
        ):
            self.odom_history.clear()
            self._reset("vehicle_teleport_or_map_change")

        self.last_odom_stamp_ns = stamp
        self.last_odom_pos = (x, y)

        self.odom_history.append((stamp, x, y, yaw))

    def _lookup_odom(self, target_stamp_ns: int):
        """Interpolate vehicle pose at the cone timestamp."""

        if not self.odom_history:
            return None

        history = list(self.odom_history)

        before = None
        after = None

        for sample in history:
            if sample[0] <= target_stamp_ns:
                before = sample
            else:
                after = sample
                break

        if (
            before is not None
            and after is not None
            and after[0] > before[0]
            and target_stamp_ns - before[0] <= self.max_pose_diff_ns
            and after[0] - target_stamp_ns <= self.max_pose_diff_ns
        ):
            alpha = (
                (target_stamp_ns - before[0])
                / (after[0] - before[0])
            )

            x = before[1] + alpha * (after[1] - before[1])
            y = before[2] + alpha * (after[2] - before[2])

            dyaw = wrap_angle(after[3] - before[3])
            yaw = wrap_angle(before[3] + alpha * dyaw)

            return x, y, yaw

        closest = min(
            history,
            key=lambda item: abs(item[0] - target_stamp_ns),
        )

        if abs(closest[0] - target_stamp_ns) > self.max_pose_diff_ns:
            return None

        return closest[1], closest[2], closest[3]

    # =============================================================
    # PERCEPTION
    # =============================================================

    def _on_cones(self, msg: LandmarkArray, source: str) -> None:

        stamp = stamp_ns(msg.header.stamp)
        frame = msg.header.frame_id.lstrip("/")

        if not stamp or not frame:
            self.snapshots.pop(source, None)
            self.reason = "missing_cone_stamp_or_frame"
            self.input_error = self.reason
            return

        last = self.last_cone_stamps.get(source, 0)

        if last and stamp < last - 100_000_000:
            self._reset("cone_timestamp_rewind")
        elif last and stamp <= last:
            return

        self.last_cone_stamps[source] = stamp

        now = self.get_clock().now().nanoseconds

        if (
            now <= 0
            or stamp > now + 200_000_000
            or now - stamp > self.max_age_ns
        ):
            self.snapshots.pop(source, None)
            self.reason = "stale_or_future_cones"
            self.input_error = self.reason
            return

        tf = None

        if frame != "base_link":
            try:
                tf = self.tf_buffer.lookup_transform(
                    "base_link",
                    frame,
                    Time.from_msg(msg.header.stamp),
                    timeout=Duration(seconds=0.025),
                )
            except TransformException:
                self.snapshots.pop(source, None)
                self.reason = "missing_timestamped_transform"
                self.input_error = self.reason
                return

        observations = []

        for lm in msg.landmarks[:2048]:

            if not all(
                math.isfinite(float(v))
                for v in (
                    lm.position.x,
                    lm.position.y,
                    lm.position.z,
                    lm.probability,
                )
            ):
                continue

            try:
                if tf is not None:
                    x, y = transform_point(lm.position, tf)
                else:
                    x = float(lm.position.x)
                    y = float(lm.position.y)

            except ValueError:
                self.snapshots.pop(source, None)
                self.reason = "invalid_timestamped_transform"
                self.input_error = self.reason
                return

            observations.append(
                (x, y, int(lm.type), float(lm.probability))
            )

        self.snapshots[source] = (
            stamp,
            msg.header.stamp,
            tuple(observations),
        )

        self.input_error = None

    # =============================================================
    # MAIN PLANNING LOOP
    # =============================================================

    def _recent(self, now_ns: int, stamp: int) -> bool:
        return (
            stamp > 0
            and -200_000_000 <= now_ns - stamp <= self.max_age_ns
        )

    def _tick(self) -> None:

        now = self.get_clock().now().nanoseconds

        if self.last_clock_ns and now < self.last_clock_ns - 100_000_000:
            self._reset("simulation_clock_rewind")

        self.last_clock_ns = now

        if now <= 0:
            self.reason = "waiting_for_sim_clock"
            return

        sources = (
            ("map", "perception")
            if self.source == "auto"
            else (self.source,)
        )

        candidate_snap = None

        for src in sources:
            snap = self.snapshots.get(src)

            if snap is not None and self._recent(now, snap[0]):
                candidate_snap = (src, snap)
                break

        if candidate_snap is None:
            self.reason = self.input_error or "waiting_for_fresh_cones"
            return

        _, (obs_stamp_ns, obs_stamp_msg, observations) = candidate_snap

        if obs_stamp_ns <= self.last_processed_cone_stamp_ns:
            return

        self.last_processed_cone_stamp_ns = obs_stamp_ns

        odom = self._lookup_odom(obs_stamp_ns)

        if odom is None:
            self.reason = "missing_synchronized_odometry"
            return

        car_x, car_y, car_yaw = odom

        rows, _, prep_reason = prepare_cones(
            observations,
            colorless=self.is_colorless,
        )

        if rows is None:
            self.reason = prep_reason
            return

        cones_tensor = torch.tensor(
            rows,
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            prediction = self.model.predict(
                cones_tensor,
                persist_state=False,
            )

        raw = prediction.detach().cpu().numpy()

        # Original model outputs 15 points in (right, forward).
        # Keep the first 8 and convert to REP-103 (forward, left).
        if raw.ndim != 2 or raw.shape[1] != 2:
            self.reason = "invalid_model_output_shape"
            return

        raw = raw[:8]

        if raw.shape[0] < 2 or not np.isfinite(raw).all():
            self.reason = "invalid_model_output"
            return

        local_points = tuple(
            (float(point[1]), -float(point[0]))
            for point in raw
        )

        # Transform local base_link points into global map coordinates.
        cos_y = math.cos(car_yaw)
        sin_y = math.sin(car_yaw)

        global_points = tuple(
            (
                car_x + lx * cos_y - ly * sin_y,
                car_y + lx * sin_y + ly * cos_y,
            )
            for lx, ly in local_points
        )

        result = self.path_manager.update(
            global_points,
            car_x,
            car_y,
            car_yaw,
            obs_stamp_ns,
        )

        if result.points:
            self.global_path_pub.publish(
                self._build_path_msg(
                    result.points,
                    "map",
                    obs_stamp_msg,
                )
            )
            self.had_global_path = True
            self.reason = "ok"
        else:
            self._clear_path()
            self.reason = result.reason

    # =============================================================
    # PATH PUBLISHING
    # =============================================================

    def _build_path_msg(self, points, frame_id: str, stamp_msg) -> Path:

        path_msg = Path()
        path_msg.header.stamp = stamp_msg
        path_msg.header.frame_id = frame_id

        n = len(points)

        for idx, (x, y) in enumerate(points):

            ps = PoseStamped()
            ps.header = path_msg.header

            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.position.z = 0.0

            if n >= 2:

                if idx < n - 1:
                    dx = points[idx + 1][0] - x
                    dy = points[idx + 1][1] - y
                else:
                    dx = x - points[idx - 1][0]
                    dy = y - points[idx - 1][1]

                yaw = math.atan2(dy, dx)

                ps.pose.orientation.z = math.sin(0.5 * yaw)
                ps.pose.orientation.w = math.cos(0.5 * yaw)

            else:
                ps.pose.orientation.w = 1.0

            path_msg.poses.append(ps)

        return path_msg

    def _clear_path(self) -> None:

        if not self.had_global_path:
            return

        empty = Path()
        empty.header.stamp = self.get_clock().now().to_msg()
        empty.header.frame_id = "map"

        self.global_path_pub.publish(empty)
        self.had_global_path = False


def main(args=None):

    rclpy.init(args=args)
    node = None

    try:
        node = GlobalPlanningDlNode()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

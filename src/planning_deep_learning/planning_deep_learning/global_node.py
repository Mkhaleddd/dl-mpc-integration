#!/usr/bin/env python3
"""CARLA & MPCC compatible Global Persistent Deep-Learning Path Planner."""

from collections import deque
from dataclasses import fields
import json
import math
import os
import sys
import time


def _ensure_torch_runtime_env() -> None:
    """Ensure PyTorch's bundled CUDA/cuDNN libs precede ASURT inference-cuda."""
    candidate_sites = [
        os.path.expanduser("~/.local/lib/python3.10/site-packages"),
        f"/home/{os.environ.get('USER', 'maria')}/.local/lib/python3.10/site-packages",
    ]
    torch_site = next(
        (p for p in candidate_sites if os.path.isdir(os.path.join(p, "torch"))),
        None,
    )
    if torch_site and torch_site not in sys.path:
        sys.path.append(torch_site)

    if os.environ.get("_ASURT_DL_TORCH_ENV") == "1" or not torch_site:
        return

    lib_dirs = []
    nvidia_root = os.path.join(torch_site, "nvidia")
    if os.path.isdir(nvidia_root):
        for pkg in sorted(os.listdir(nvidia_root)):
            lib_dir = os.path.join(nvidia_root, pkg, "lib")
            if os.path.isdir(lib_dir):
                lib_dirs.append(lib_dir)
    torch_lib = os.path.join(torch_site, "torch", "lib")
    if os.path.isdir(torch_lib):
        lib_dirs.append(torch_lib)

    cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
    cur_parts = [p for p in cur_ld.split(":") if p]
    filtered_parts = [p for p in cur_parts if "inference-cuda" not in p]
    new_parts = lib_dirs + [p for p in filtered_parts if p not in lib_dirs]
    new_ld = ":".join(new_parts)

    if lib_dirs and new_ld != cur_ld:
        os.environ["LD_LIBRARY_PATH"] = new_ld
        os.environ["_ASURT_DL_TORCH_ENV"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])


_ensure_torch_runtime_env()

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
import torch

from ament_index_python.packages import get_package_share_directory
from asurt_msgs.msg import LandmarkArray
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from planning_deep_learning import model
from planning_deep_learning.core import (
    Limits,
    check_prediction,
    prepare_cones,
    raw_prediction_points,
)
from planning_deep_learning.path_manager import (
    PathManagerConfig,
    PersistentPathManager,
    compute_pose_confidence,
)

try:
    from tf_helper.StatusPublisher import StatusPublisher
except ImportError:  # pragma: no cover - optional in isolated test domains
    StatusPublisher = None


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def transform_point(position, transform):
    """Apply timestamped 3-D TF and project landmark onto base_link XY."""
    t = transform.transform.translation
    q = transform.transform.rotation
    x, y, z = float(position.x), float(position.y), float(position.z)
    qx, qy, qz, qw = float(q.x), float(q.y), float(q.z), float(q.w)
    norm = qx * qx + qy * qy + qz * qz + qw * qw
    if not 0.98 <= norm <= 1.02:
        raise ValueError("invalid_transform_rotation")
    cx, cy, cz = qy * z - qz * y, qz * x - qx * z, qx * y - qy * x
    ccx, ccy = qy * cz - qz * cy, qz * cx - qx * cz
    return x + 2.0 * (qw * cx + ccx) + t.x, y + 2.0 * (qw * cy + ccy) + t.y


def default_model_path() -> str:
    try:
        share_dir = get_package_share_directory("planning_deep_learning")
    except Exception:
        share_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(share_dir, "Completed_Models", "best_model.pt")


class GlobalPlanningDlNode(Node):
    """Transforms local LSTM waypoints into a smoothed global persistent path."""

    def __init__(self, model_path_override: str = ""):
        super().__init__("global_planning_dl")

        self.status = StatusPublisher("/status/planning_node", self) if StatusPublisher else None
        if self.status is not None:
            self.status.starting()

        # ---------------------------------------------------------
        # PARAMETERS
        # ---------------------------------------------------------
        defaults = (
            ("model_path", model_path_override or default_model_path()),
            ("input_source", "perception"),  # perception | map | auto
            ("perception_topic", "/perception_landmarks"),
            ("global_cones_topic", "/map/global_cones"),
            ("odometry_topic", "/odom"),
            ("global_path_topic", "/planning/path"),
            ("local_path_topic", "/planning/deep_learning/local_path"),
            ("raw_path_topic", "/planning/deep_learning/raw_path"),
            ("markers_topic", "/planning/deep_learning/global_markers"),
            ("status_topic", "/planning/deep_learning/global_status"),
            ("publish_shared_path", True),
            ("publish_local_path", True),
            ("publish_raw_path", True),
            ("publish_markers", True),
            ("stateful_lstm", False),
            ("state_reset_gap_s", 0.5),
            ("use_corridor_gate", True),
            ("max_age_s", 0.7),
            ("max_pose_time_difference_s", 0.15),
            ("teleport_distance_m", 8.0),
            ("planning_period_s", 0.1),
            ("enable_plot", False),
        )
        for name, value in defaults:
            self.declare_parameter(name, value)
        for field in fields(Limits):
            self.declare_parameter(field.name, getattr(Limits(), field.name))
        for field in fields(PathManagerConfig):
            self.declare_parameter(field.name, getattr(PathManagerConfig(), field.name))

        p = lambda key: self.get_parameter(key).value

        self.limits = Limits(**{f.name: p(f.name) for f in fields(Limits)})
        self.path_cfg = PathManagerConfig(**{f.name: p(f.name) for f in fields(PathManagerConfig)})
        self.source = str(p("input_source"))
        if self.source not in ("perception", "map", "auto"):
            raise ValueError("input_source must be perception, map, or auto")

        self.max_age_ns = int(max(0.1, float(p("max_age_s"))) * 1e9)
        self.max_pose_diff_ns = int(max(0.02, float(p("max_pose_time_difference_s"))) * 1e9)
        self.state_reset_gap_ns = int(max(0.05, float(p("state_reset_gap_s"))) * 1e9)
        self.teleport_distance_m = max(1.0, float(p("teleport_distance_m")))
        self.stateful_lstm = bool(p("stateful_lstm"))
        self.use_corridor_gate = bool(p("use_corridor_gate"))
        self.publish_shared_path = bool(p("publish_shared_path"))
        self.publish_local_path = bool(p("publish_local_path"))
        self.publish_raw_path = bool(p("publish_raw_path"))
        self.publish_markers = bool(p("publish_markers"))
        self.enable_plot = bool(p("enable_plot"))

        # ---------------------------------------------------------
        # MODEL
        # ---------------------------------------------------------
        model_path = str(p("model_path")) or default_model_path()
        self.model = None
        self.is_colorless = "colorless" in model_path.lower()
        self.device = torch.device("cpu")
        self.model_error = None

        self.get_logger().info("--- Initializing Global Deep Learning Planner ---")
        try:
            self.model = model.createModel(model_path)
            self.device = next(self.model.parameters()).device
            self.get_logger().info(
                f"Model loaded: {model_path} | colorless={self.is_colorless} | "
                f"device={self.device} | stateful_lstm={self.stateful_lstm}"
            )
        except Exception as exc:
            self.model_error = f"{type(exc).__name__}: {exc}"
            if self.status is not None:
                self.status.error(self.model_error)
            self.get_logger().error(f"Failed to load model: {self.model_error}")
            raise

        # ---------------------------------------------------------
        # STATE & PERSISTENT PATH MANAGER
        # ---------------------------------------------------------
        self.odom_history = deque(maxlen=300)
        self.last_odom_stamp_ns = 0
        self.last_odom_pos = None
        self.snapshots = {}
        self.last_cone_stamps = {}
        self.last_clock_ns = 0
        self.last_processed_cone_stamp_ns = 0
        self.last_inference_stamp_ns = 0
        self.last_inference_ms = None
        self.input_error = None
        self.reason = "waiting_for_cones"
        self.had_global_path = False
        self.had_local_path = False

        self.path_manager = PersistentPathManager(self.path_cfg)
        self.tf_buffer = Buffer(cache_time=Duration(seconds=5))
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---------------------------------------------------------
        # SUBSCRIPTIONS & PUBLISHERS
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

        self.global_path_pub = (
            self.create_publisher(Path, str(p("global_path_topic")), 10)
            if self.publish_shared_path
            else None
        )
        self.local_path_pub = (
            self.create_publisher(Path, str(p("local_path_topic")), 10)
            if self.publish_local_path
            else None
        )
        self.raw_path_pub = (
            self.create_publisher(Path, str(p("raw_path_topic")), 10)
            if self.publish_raw_path
            else None
        )
        self.marker_pub = (
            self.create_publisher(MarkerArray, str(p("markers_topic")), 10)
            if self.publish_markers
            else None
        )
        self.status_pub = self.create_publisher(String, str(p("status_topic")), 10)
        self.latency_pub = self.create_publisher(
            Float32, "/planning/deep_learning/global_inference_ms", 10
        )

        self._fig = None
        self._ax = None
        if self.enable_plot:
            import matplotlib.pyplot as plt
            self._plt = plt
            self._fig, self._ax = plt.subplots()
            plt.show(block=False)

        if self.status is not None:
            self.create_timer(0.1, self.status.running)
            self.status.ready()

        self.create_timer(max(0.05, float(p("planning_period_s"))), self._tick)

        # When launched directly as a node (e.g., via System Manager without a
        # launch file or -p use_sim_time:=true), auto-enable use_sim_time once
        # CARLA's /clock topic is detected, unless explicitly overridden on CLI.
        self._clock_sub = None
        explicit_sim_time = any("use_sim_time" in arg for arg in sys.argv[1:])
        if not explicit_sim_time and not self.get_parameter("use_sim_time").value:
            if self.count_publishers("/clock") > 0:
                self._enable_sim_time()
            else:
                self._clock_sub = self.create_subscription(
                    Clock,
                    "/clock",
                    self._on_clock_detect,
                    qos_profile_sensor_data,
                )

    def _enable_sim_time(self) -> None:
        if not self.get_parameter("use_sim_time").value:
            self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
            self.get_logger().info("Detected /clock; enabled use_sim_time:=true automatically.")
        if self._clock_sub is not None:
            self.destroy_subscription(self._clock_sub)
            self._clock_sub = None

    def _on_clock_detect(self, _msg: Clock) -> None:
        self._enable_sim_time()

    # =============================================================
    # RESET & ODOMETRY
    # =============================================================

    def _reset(self, reason: str) -> None:
        self.get_logger().info(f"Resetting global path state: {reason}")
        self.snapshots.clear()
        self.last_cone_stamps.clear()
        self.last_processed_cone_stamp_ns = 0
        self.last_inference_stamp_ns = 0
        self.input_error = reason
        self.reason = reason
        self.path_manager.reset()
        if self.model is not None:
            self.model.empty_state()
        self._clear_paths()

    def _on_odom(self, msg: Odometry) -> None:
        frame = msg.header.frame_id.lstrip("/")
        if frame and frame != "map":
            return
        pos_pt = msg.pose.pose.position
        q = msg.pose.pose.orientation
        x, y = float(pos_pt.x), float(pos_pt.y)
        qx, qy, qz, qw = float(q.x), float(q.y), float(q.z), float(q.w)
        norm = qx * qx + qy * qy + qz * qz + qw * qw
        if not (math.isfinite(x) and math.isfinite(y) and 0.5 <= norm <= 1.5):
            return

        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        if not math.isfinite(yaw):
            return

        stamp = stamp_ns(msg.header.stamp) or self.get_clock().now().nanoseconds
        if self.last_odom_stamp_ns and stamp < self.last_odom_stamp_ns - 100_000_000:
            self.odom_history.clear()
            self._reset("odometry_rewind")
        elif (
            self.last_odom_pos is not None
            and math.hypot(x - self.last_odom_pos[0], y - self.last_odom_pos[1])
            > self.teleport_distance_m
        ):
            self.odom_history.clear()
            self._reset("vehicle_teleport_or_map_change")

        pose_conf = compute_pose_confidence(msg.pose.covariance)
        self.last_odom_stamp_ns = stamp
        self.last_odom_pos = (x, y)
        self.odom_history.append((stamp, x, y, yaw, pose_conf))

    def _lookup_odom(self, target_stamp_ns: int):
        """Interpolate odometry pose at target_stamp_ns, or use nearest within limit."""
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
            and (after[0] - before[0]) > 0
            and (target_stamp_ns - before[0]) <= self.max_pose_diff_ns
            and (after[0] - target_stamp_ns) <= self.max_pose_diff_ns
        ):
            alpha = (target_stamp_ns - before[0]) / (after[0] - before[0])
            x = before[1] + alpha * (after[1] - before[1])
            y = before[2] + alpha * (after[2] - before[2])
            dyaw = wrap_angle(after[3] - before[3])
            yaw = wrap_angle(before[3] + alpha * dyaw)
            conf = min(before[4], after[4])
            return x, y, yaw, conf

        closest = min(history, key=lambda item: abs(item[0] - target_stamp_ns))
        if abs(closest[0] - target_stamp_ns) > self.max_pose_diff_ns:
            return None
        return closest[1], closest[2], closest[3], closest[4]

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
        if now <= 0 or stamp > now + 200_000_000 or (now - stamp) > self.max_age_ns:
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
                for v in (lm.position.x, lm.position.y, lm.position.z, lm.probability)
            ):
                continue
            try:
                x, y = (
                    transform_point(lm.position, tf)
                    if tf is not None
                    else (float(lm.position.x), float(lm.position.y))
                )
            except ValueError:
                self.snapshots.pop(source, None)
                self.reason = "invalid_timestamped_transform"
                self.input_error = self.reason
                return
            observations.append((x, y, int(lm.type), float(lm.probability)))

        self.snapshots[source] = (stamp, msg.header.stamp, tuple(observations))
        self.input_error = None

    # =============================================================
    # MAIN PLANNING LOOP
    # =============================================================

    def _recent(self, now_ns: int, stamp: int) -> bool:
        return stamp > 0 and -200_000_000 <= (now_ns - stamp) <= self.max_age_ns

    def _tick(self) -> None:
        now = self.get_clock().now().nanoseconds
        if self.last_clock_ns and now < self.last_clock_ns - 100_000_000:
            self._reset("simulation_clock_rewind")
        self.last_clock_ns = now

        result = None
        chosen_source = None
        raw_map_points = ()

        if now <= 0:
            self.reason = "waiting_for_sim_clock"
        elif self.model is None:
            self.reason = "model_unavailable"
        else:
            sources = ("map", "perception") if self.source == "auto" else (self.source,)
            candidate_snap = None
            for src in sources:
                snap = self.snapshots.get(src)
                if snap is not None and self._recent(now, snap[0]):
                    candidate_snap = (src, snap)
                    break

            if candidate_snap is None:
                self.reason = self.input_error or "waiting_for_fresh_cones"
            else:
                chosen_source, (obs_stamp_ns, obs_stamp_msg, observations) = candidate_snap
                if obs_stamp_ns > self.last_processed_cone_stamp_ns:
                    self.last_processed_cone_stamp_ns = obs_stamp_ns
                    odom = self._lookup_odom(obs_stamp_ns)
                    if odom is None:
                        self.reason = "missing_synchronized_odometry"
                    else:
                        car_x, car_y, car_yaw, pose_conf = odom
                        rows, observed, prep_reason = prepare_cones(
                            observations, self.limits, colorless=self.is_colorless
                        )
                        if rows is None:
                            self.reason = prep_reason
                            if self.path_manager.last_published_path:
                                result = self.path_manager.update(
                                    (), car_x, car_y, car_yaw, obs_stamp_ns,
                                    pose_confidence=pose_conf,
                                )
                        else:
                            if (
                                self.stateful_lstm
                                and self.last_inference_stamp_ns > 0
                                and (obs_stamp_ns - self.last_inference_stamp_ns)
                                > self.state_reset_gap_ns
                            ):
                                self.model.empty_state()

                            cones_tensor = torch.tensor(
                                rows, dtype=torch.float32, device=self.device
                            )
                            t0 = time.monotonic()
                            with torch.no_grad():
                                pred = self.model.predict(
                                    cones_tensor, persist_state=self.stateful_lstm
                                )
                            infer_ms = (time.monotonic() - t0) * 1000.0
                            self.last_inference_stamp_ns = obs_stamp_ns
                            self.last_inference_ms = infer_ms
                            self.latency_pub.publish(Float32(data=float(infer_ms)))

                            raw_np = pred.detach().cpu().numpy()
                            raw_local = raw_prediction_points(raw_np)
                            if self.raw_path_pub is not None and raw_local:
                                self.raw_path_pub.publish(
                                    self._build_path_msg(raw_local, "base_link", obs_stamp_msg)
                                )

                            if self.use_corridor_gate:
                                valid_local, gate_reason, _ = check_prediction(
                                    raw_np, observed, self.limits
                                )
                            else:
                                valid_local = tuple(
                                    pt for pt in raw_local if pt[0] >= 0.0
                                )
                                gate_reason = "ok" if len(valid_local) >= 2 else "invalid_raw_path"

                            if gate_reason != "ok":
                                self.reason = gate_reason
                                result = self.path_manager.update(
                                    (), car_x, car_y, car_yaw, obs_stamp_ns,
                                    pose_confidence=pose_conf,
                                )
                            else:
                                cos_y = math.cos(car_yaw)
                                sin_y = math.sin(car_yaw)
                                new_map = tuple(
                                    (
                                        car_x + lx * cos_y - ly * sin_y,
                                        car_y + lx * sin_y + ly * cos_y,
                                    )
                                    for lx, ly in valid_local
                                )
                                raw_map_points = new_map
                                result = self.path_manager.update(
                                    new_map,
                                    car_x,
                                    car_y,
                                    car_yaw,
                                    obs_stamp_ns,
                                    pose_confidence=pose_conf,
                                    lstm_confidence=1.0,
                                )
                                self.reason = result.reason

                            if result is not None:
                                if result.valid and result.points:
                                    self._publish_valid_outputs(
                                        result.points,
                                        raw_map_points,
                                        obs_stamp_msg,
                                        car_x,
                                        car_y,
                                        car_yaw,
                                    )
                                else:
                                    self._clear_paths()

                                if self.enable_plot:
                                    self._update_plot(rows, raw_np)

        status_payload = {
            "state": (
                "active"
                if (result is not None and result.valid and result.fallback_level == 0)
                else "fallback"
                if (result is not None and result.valid and result.fallback_level > 0)
                else "ready"
                if self.had_global_path
                else "unavailable"
            ),
            "reason": self.reason,
            "source": chosen_source,
            "path_frame": "map",
            "valid": bool(self.had_global_path),
            "frozen_points": len(self.path_manager.frozen_path),
            "active_points": len(self.path_manager.active_path),
            "total_points": len(self.path_manager.last_published_path),
            "fallback_level": result.fallback_level if result is not None else None,
            "effective_alpha": round(result.effective_alpha, 4) if result is not None else None,
            "pose_confidence": round(result.pose_confidence, 4) if result is not None else None,
            "matched_count": result.matched_count if result is not None else 0,
            "dropped_in_gate": result.dropped_in_gate if result is not None else 0,
            "extended_count": result.extended_count if result is not None else 0,
            "loop_closed": self.path_manager.loop_closed,
            "consecutive_failures": self.path_manager.consecutive_failures,
            "inference_ms": (
                round(self.last_inference_ms, 3)
                if self.last_inference_ms is not None
                else None
            ),
            "stateful_lstm": self.stateful_lstm,
            "model_error": self.model_error,
        }
        self.status_pub.publish(String(data=json.dumps(status_payload, sort_keys=True)))

    # =============================================================
    # PUBLISHERS & VISUALIZATION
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

    def _publish_valid_outputs(
        self,
        global_points,
        raw_map_points,
        stamp_msg,
        car_x: float,
        car_y: float,
        car_yaw: float,
    ) -> None:
        if self.global_path_pub is not None:
            self.global_path_pub.publish(self._build_path_msg(global_points, "map", stamp_msg))
            self.had_global_path = True

        if self.local_path_pub is not None and self.path_manager.active_path:
            cos_y = math.cos(car_yaw)
            sin_y = math.sin(car_yaw)
            local_pts = [
                (
                    (px - car_x) * cos_y + (py - car_y) * sin_y,
                    -(px - car_x) * sin_y + (py - car_y) * cos_y,
                )
                for px, py in self.path_manager.active_path
            ]
            self.local_path_pub.publish(self._build_path_msg(local_pts, "base_link", stamp_msg))
            self.had_local_path = True

        if self.marker_pub is not None:
            self._publish_markers(stamp_msg, raw_map_points)

    def _clear_paths(self) -> None:
        now_msg = self.get_clock().now().to_msg()
        if self.had_global_path and self.global_path_pub is not None:
            empty = Path()
            empty.header.stamp = now_msg
            empty.header.frame_id = "map"
            self.global_path_pub.publish(empty)
            self.had_global_path = False
        if self.had_local_path and self.local_path_pub is not None:
            empty_local = Path()
            empty_local.header.stamp = now_msg
            empty_local.header.frame_id = "base_link"
            self.local_path_pub.publish(empty_local)
            self.had_local_path = False

    def _publish_markers(self, stamp_msg, raw_map_points) -> None:
        markers = MarkerArray()
        specs = (
            ("frozen_path", 0, self.path_manager.frozen_path, (0.35, 0.55, 0.95), 0.14),
            ("active_path", 1, self.path_manager.active_path, (0.10, 0.95, 0.35), 0.16),
            ("raw_lstm_map", 2, raw_map_points, (1.00, 0.55, 0.10), 0.10),
        )
        for ns, mid, pts, (r, g, b), width in specs:
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = stamp_msg
            marker.ns = ns
            marker.id = mid
            if len(pts) >= 2:
                marker.type = Marker.LINE_STRIP
                marker.action = Marker.ADD
                marker.pose.orientation.w = 1.0
                marker.scale.x = width
                marker.color.r, marker.color.g, marker.color.b, marker.color.a = r, g, b, 0.95
                marker.points = [Point(x=float(px), y=float(py), z=0.05) for px, py in pts]
            else:
                marker.action = Marker.DELETE
            markers.markers.append(marker)
        self.marker_pub.publish(markers)

    def _update_plot(self, rows, raw_np) -> None:
        if self._ax is None:
            return
        cones = np.asarray(rows, dtype=np.float32)
        self._ax.clear()
        self._ax.set_title("Deep Learning Planner - Local Prediction")
        self._ax.set_xlabel("X (Model: Right)")
        self._ax.set_ylabel("Y (Model: Forward)")
        self._ax.grid(True)
        if self.is_colorless:
            nz = cones[(cones[:, 0] != 0) | (cones[:, 1] != 0)]
            if len(nz) > 0:
                self._ax.plot(nz[:, 0], nz[:, 1], "ko", markersize=6, label="Cones")
        else:
            blue = cones[cones[:, 2] == 1][:, :2]
            yellow = cones[cones[:, 3] == 1][:, :2]
            if len(blue) > 0:
                self._ax.plot(blue[:, 0], blue[:, 1], "bo", markersize=6, label="Blue Cones")
            if len(yellow) > 0:
                self._ax.plot(yellow[:, 0], yellow[:, 1], "yo", markersize=6, label="Yellow Cones")
        if len(raw_np) > 0:
            self._ax.plot(raw_np[:, 0], raw_np[:, 1], "r-", linewidth=2, label="LSTM")
        self._ax.legend(loc="upper right")
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()
        self._plt.pause(0.001)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = GlobalPlanningDlNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

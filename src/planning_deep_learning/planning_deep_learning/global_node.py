
#!/usr/bin/env python3
import os
import math
from collections import deque

import numpy as np
import torch
import matplotlib.pyplot as plt

import rclpy
from rclpy.node import Node

from visualization_msgs.msg import MarkerArray
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import Pose, PoseStamped

from ament_index_python.packages import get_package_share_directory
from planning_deep_learning import model
from tf_helper.StatusPublisher import StatusPublisher


class GlobalPlanningDlNode(Node):

    def __init__(self, modelPath: str):
        super().__init__("global_planning_dl")

        self.status = StatusPublisher("/status/planning_node", self)
        self.status.starting()
        self.status_timer = self.create_timer(0.1, self.status.running)
        self.status.ready()

        self.car_x = 0.0
        self.car_y = 0.0
        self.car_yaw = 0.0

        # Store recent odometry messages to match perception timestamps.
        self.odom_history = deque(maxlen=50)

        # Maximum allowed time difference between perception and odometry.
        self.max_pose_time_difference = 0.1

        # Maximum distance for considering two waypoints a match.
        self.waypoint_match_distance = 0.5

        # Influence of the new prediction during averaging.
        self.alpha = 0.3

        # Keep only the first 8 predicted waypoints.
        self.trimmed_value = 8

        # Points behind the car. These will never be modified again.
        self.frozen_path = []

        # Points ahead of the car. These can be updated by new predictions.
        self.active_path = []

        self.get_logger().info("--- Initializing Tracking Mode ---")

        try:
            self.model = model.createModel(modelPath)
            self.is_colorless = "colorless" in modelPath.lower()

            self.get_logger().info(
                f"Successfully loaded model from: {modelPath} "
                f"(Colorless: {self.is_colorless})"
            )

        except Exception as e:
            self.get_logger().error(f"Failed to load model: {str(e)}")
            raise

        # Latest LSTM prediction in local model coordinates.
        self.path = None

        # Tensor containing the cones passed to the model.
        self.conesList = None

        self.odom_sub = self.create_subscription(
            Odometry,
            "/aft_mapped_adjusted",
            self.odom_callback,
            10
        )

        self.subscriber1 = self.create_subscription(
            MarkerArray,
            "/cone_map_marker",
            self.receiveFromPerception,
            10
        )

        self.publisher = self.create_publisher(
            Path,
            "/path",
            10
        )

        self.fig, self.ax = plt.subplots()
        plt.show(block=False)

    def odom_callback(self, msg: Odometry):

        self.car_x = msg.pose.pose.position.x
        self.car_y = msg.pose.pose.position.y

        # Convert quaternion orientation into yaw.
        q = msg.pose.pose.orientation

        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)

        self.car_yaw = math.atan2(siny_cosp, cosy_cosp)

        # Convert ROS timestamp into seconds.
        stamp = msg.header.stamp
        timestamp = stamp.sec + stamp.nanosec * 1e-9

        # Save this odometry measurement.
        self.odom_history.append({
            "timestamp": timestamp,
            "x": self.car_x,
            "y": self.car_y,
            "yaw": self.car_yaw
        })

    def get_closest_odom(self, perception_timestamp):

        if not self.odom_history:
            return None

        closest_odom = min(
            self.odom_history,
            key=lambda odom: abs(
                odom["timestamp"] - perception_timestamp
            )
        )

        time_difference = abs(
            closest_odom["timestamp"] - perception_timestamp
        )

        if time_difference > self.max_pose_time_difference:
            return None

        return closest_odom

    def receiveFromPerception(self, msg: MarkerArray):

        visible_cones = []

        for marker in msg.markers:

            # Cones are already relative to the car.
            x_local = marker.pose.position.x
            y_local = marker.pose.position.y

            # Convert ROS coordinates into model coordinates.
            # Model: X = right, Y = forward.
            x_model = -y_local
            y_model = x_local

            dist = math.hypot(x_model, y_model)

            # Read marker color.
            r = marker.color.r
            g = marker.color.g
            b = marker.color.b

            is_white = r > 0.95 and g > 0.95 and b > 0.95
            is_blue = b > 0.80 and g < 0.45 and r < 0.45
            is_yellow = r > 0.70 and g > 0.70 and b < 0.45

            if is_white:
                continue

            # Prepare features according to the loaded model.
            if self.is_colorless:

                visible_cones.append((
                    dist,
                    [x_model, y_model],
                    marker.header.stamp
                ))

            else:

                if is_blue:
                    visible_cones.append((
                        dist,
                        [x_model, y_model, 1.0, 0.0],
                        marker.header.stamp
                    ))

                elif is_yellow:
                    visible_cones.append((
                        dist,
                        [x_model, y_model, 0.0, 1.0],
                        marker.header.stamp
                    ))

        # Sort cones by distance from the car.
        visible_cones.sort(key=lambda item: item[0])

        # Keep the nearest 10 cones.
        MAX_CONES = 10
        nearest_cones = visible_cones[:MAX_CONES]

        cones_features = [item[1] for item in nearest_cones]

        if not cones_features:
            self.get_logger().warn("No cones passed the filters.")
            return

        # Get timestamps of selected cones.
        cone_timestamps = [
            item[2].sec + item[2].nanosec * 1e-9
            for item in nearest_cones
        ]

        # Use median timestamp as representative perception time.
        frame_timestamp = float(np.median(cone_timestamps))

        # Find corresponding odometry measurement.
        matched_odom = self.get_closest_odom(frame_timestamp)

        if matched_odom is None:
            self.get_logger().warn(
                "No sufficiently close odometry measurement. Skipping frame."
            )
            return

        # Convert cone features into NumPy array.
        cones_array = np.array(cones_features, dtype=np.float32)

        feature_dim = 2 if self.is_colorless else 4

        # Pad missing cones with zeros.
        if len(cones_array) < MAX_CONES:

            pad = np.zeros(
                (MAX_CONES - len(cones_array), feature_dim),
                dtype=np.float32
            )

            cones_array = np.concatenate(
                [cones_array, pad],
                axis=0
            )

        # Convert to tensor and move to available device.
        device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

        self.conesList = torch.tensor(
            cones_array,
            dtype=torch.float32
        ).to(device)

        # Run prediction and path processing.
        self.send_to_control(matched_odom)


    def send_to_control(self, matched_odom):
        # Run the LSTM model.
        raw_prediction = self.model.predict(self.conesList)[0]

        # Keep only the first 8 points.
        self.path = (
            raw_prediction.detach().cpu().numpy()[:self.trimmed_value]
        )

        if self.path is None or len(self.path) == 0:
            self.get_logger().warn("Empty path prediction.")
            return

        # Use odometry matched to this perception frame.
        car_x = matched_odom["x"]
        car_y = matched_odom["y"]
        car_yaw = matched_odom["yaw"]

        cos_yaw = math.cos(car_yaw)
        sin_yaw = math.sin(car_yaw)

        # Store the new prediction in global coordinates.
        new_global_points = []

        for dataPoint in self.path:

            # Model coordinates: X = right, Y = forward.
            # ROS local coordinates: X = forward, Y = left.
            x_local = float(dataPoint[1])
            y_local = -float(dataPoint[0])

            # Transform local coordinates into global coordinates.
            x_global = car_x + (
                x_local * cos_yaw - y_local * sin_yaw
            )

            y_global = car_y + (
                x_local * sin_yaw + y_local * cos_yaw
            )

            new_global_points.append([x_global, y_global])

        # Update the continuous global path buffer.
        self.update_global_path(new_global_points)

        # Publish frozen path + active path.
        self.publish_global_path()

        # Update local visualization.
        self.update_plot()

    def find_ordered_matches(self, old_path, new_path):
        """
        Find one-to-one matches between two ordered waypoint sequences.

        A match is allowed only when the Euclidean distance is within
        waypoint_match_distance.

        The algorithm:
        1. Maximizes the number of valid matches.
        2. Minimizes total matching distance when match counts are equal.
        3. Preserves waypoint order.
        """

        old_count = len(old_path)
        new_count = len(new_path)

        # Each cell stores:
        # (number_of_matches, total_matching_distance)
        dp = [
            [(0, 0.0) for _ in range(new_count + 1)]
            for _ in range(old_count + 1)
        ]

        decisions = [
            [None for _ in range(new_count + 1)]
            for _ in range(old_count + 1)
        ]

        for i in range(1, old_count + 1):

            for j in range(1, new_count + 1):

                # Option 1: skip old point.
                best_score = dp[i - 1][j]
                best_action = "skip_old"

                # Option 2: skip new point.
                skip_new_score = dp[i][j - 1]

                if (
                    skip_new_score[0] > best_score[0]
                    or (
                        skip_new_score[0] == best_score[0]
                        and skip_new_score[1] < best_score[1]
                    )
                ):
                    best_score = skip_new_score
                    best_action = "skip_new"

                # Option 3: match points if close enough.
                distance = math.hypot(
                    old_path[i - 1][0] - new_path[j - 1][0],
                    old_path[i - 1][1] - new_path[j - 1][1]
                )

                if distance <= self.waypoint_match_distance:

                    previous_score = dp[i - 1][j - 1]

                    match_score = (
                        previous_score[0] + 1,
                        previous_score[1] + distance
                    )

                    if (
                        match_score[0] > best_score[0]
                        or (
                            match_score[0] == best_score[0]
                            and match_score[1] < best_score[1]
                        )
                    ):
                        best_score = match_score
                        best_action = "match"

                dp[i][j] = best_score
                decisions[i][j] = best_action

        # Reconstruct the matched index pairs.
        matches = []

        i = old_count
        j = new_count

        while i > 0 and j > 0:

            action = decisions[i][j]

            if action == "match":

                matches.append((i - 1, j - 1))
                i -= 1
                j -= 1

            elif action == "skip_old":

                i -= 1

            elif action == "skip_new":

                j -= 1

            else:
                break

        matches.reverse()

        return matches

    def update_global_path(self, new_global_points):

        """
        Update the existing active global path using a new prediction.

        Matching points are averaged.
        Unmatched old points are preserved.
        New points beyond the matched section extend the path.
        Points behind the car are frozen afterward.
        """

        # First prediction: initialize the active path.
        if not self.active_path:

            self.active_path = [
                point.copy() for point in new_global_points
            ]

            self.get_logger().info(
                f"Initialized active path with "
                f"{len(self.active_path)} points."
            )

            self.freeze_points_behind_car()
            return

        # Find matching points between the existing path
        # and the new global prediction.
        matches = self.find_ordered_matches(
            self.active_path,
            new_global_points
        )

        # Without a reliable match, do not append a potentially
        # disconnected prediction to the existing path.
        if not matches:

            self.get_logger().warn(
                "No matching waypoints found. "
                "Keeping the previous active path."
            )

            self.freeze_points_behind_car()
            return

        # Map old indices to their corresponding new indices.
        match_map = {
            old_index: new_index
            for old_index, new_index in matches
        }

        matched_new_indices = {
            new_index
            for old_index, new_index in matches
        }

        updated_path = []

        last_new_index = -1

        # Walk through the existing path in order.
        for old_index, old_point in enumerate(self.active_path):

            if old_index in match_map:

                new_index = match_map[old_index]

                # Add unmatched new points before this match.
                # This keeps the new prediction's order.
                for index in range(last_new_index + 1, new_index):

                    if index not in matched_new_indices:
                        updated_path.append(
                            new_global_points[index].copy()
                        )

                new_point = new_global_points[new_index]

                # Weighted averaging:
                # 70% old point + 30% new point.
                averaged_x = (
                    (1 - self.alpha) * old_point[0]
                    + self.alpha * new_point[0]
                )

                averaged_y = (
                    (1 - self.alpha) * old_point[1]
                    + self.alpha * new_point[1]
                )

                updated_path.append([
                    averaged_x,
                    averaged_y
                ])

                last_new_index = new_index

            else:

                # Preserve old unmatched points.
                updated_path.append(old_point.copy())

        # Add new points beyond the last matched point.
        # These extend the end of the global path.
        for index in range(last_new_index + 1, len(new_global_points)):

            if index not in matched_new_indices:
                updated_path.append(
                    new_global_points[index].copy()
                )

        # Replace the old active path with the updated one.
        self.active_path = updated_path

        # Freeze points that have fallen behind the car.
        self.freeze_points_behind_car()

        self.get_logger().info(
            f"Matched points: {len(matches)} | "
            f"Frozen points: {len(self.frozen_path)} | "
            f"Active points: {len(self.active_path)}"
        )
    def freeze_points_behind_car(self):

        """
        Freeze consecutive points at the beginning of the active path
        when they are behind the car's current position and heading.

        The forward direction of the car is:
        (cos(yaw), sin(yaw)).
        """

        while self.active_path:

            point = self.active_path[0]

            # Vector from car to waypoint.
            dx = point[0] - self.car_x
            dy = point[1] - self.car_y

            # Project this vector onto the car's forward direction.
            forward_distance = (
                dx * math.cos(self.car_yaw)
                + dy * math.sin(self.car_yaw)
            )

            # Negative projection means the point is behind the car.
            if forward_distance < 0.0:

                self.frozen_path.append(
                    self.active_path.pop(0)
                )

            else:
                # Stop at the first point that is not behind.
                # The path order must be preserved.
                break


    def publish_global_path(self):

        # Complete path = frozen section + active section.
        complete_path = self.frozen_path + self.active_path

        if not complete_path:
            return

        path_msg = Path()

        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = "map"

        for point in complete_path:

            pose = Pose()

            pose.position.x = float(point[0])
            pose.position.y = float(point[1])
            pose.position.z = 0.0

            # Set a valid identity orientation.
            pose.orientation.w = 1.0

            pose_stamped = PoseStamped()
            pose_stamped.header = path_msg.header
            pose_stamped.pose = pose

            path_msg.poses.append(pose_stamped)

        self.publisher.publish(path_msg)

        self.get_logger().info(
            f"Published global path with {len(path_msg.poses)} points."
        )

    def update_plot(self):

        self.ax.clear()

        self.ax.set_title("Path Planning Live Tracking")
        self.ax.set_xlabel("X (Model: Right)")
        self.ax.set_ylabel("Y (Model: Forward)")
        self.ax.grid(True)

        # Convert cone tensor back to CPU NumPy for plotting.
        cones = self.conesList.detach().cpu().numpy()

        if self.is_colorless:

            if len(cones) > 0:
                self.ax.plot(
                    cones[:, 0],
                    cones[:, 1],
                    'ko',
                    markersize=6,
                    label='Cones'
                )

        else:

            blue_cones = cones[cones[:, 2] == 1][:, :2]
            yellow_cones = cones[cones[:, 3] == 1][:, :2]

            if len(blue_cones) > 0:
                self.ax.plot(
                    blue_cones[:, 0],
                    blue_cones[:, 1],
                    'bo',
                    markersize=6,
                    label='Blue Cones'
                )

            if len(yellow_cones) > 0:
                self.ax.plot(
                    yellow_cones[:, 0],
                    yellow_cones[:, 1],
                    'yo',
                    markersize=6,
                    label='Yellow Cones'
                )

        # Plot the latest LSTM prediction in local model coordinates.
        if self.path is not None and len(self.path) > 0:

            self.ax.plot(
                self.path[:, 0],
                self.path[:, 1],
                'r-',
                linewidth=2,
                label='Current LSTM Prediction'
            )

            self.ax.scatter(
                self.path[:, 0],
                self.path[:, 1],
                c='red',
                s=10
            )

        self.ax.legend(loc='upper right')

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

        plt.pause(0.001)


def main(args=None):

    rclpy.init(args=args)

    model_file = os.path.join(
        get_package_share_directory('planning_deep_learning'),
        'Completed_Models',
        'colorless_0-14_0.3m_POV.pt'
    )

    node = GlobalPlanningDlNode(model_file)

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info("Node stopped by user.")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

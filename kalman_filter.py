#!/usr/bin/env python3

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from hippo_msgs.msg import RangeMeasurement, RangeMeasurementArray
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from tf_transformations import euler_from_quaternion, quaternion_matrix


class PositionKalmanFilter(Node):

    def __init__(self):
        super().__init__(node_name='position_kalman_filter')

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.num_states = 3

        self.init_params()
        self.add_on_set_parameters_callback(self.on_params_changed)

        self.time_last_prediction = self.get_clock().now()

        self.state = np.zeros((self.num_states, 1))

        self.P = 0.1 * np.eye(self.num_states)

        self.Q = (self.process_noise_position_stddev**2) * np.eye(
            self.num_states)

        self.tag_poses = np.array([
            [0.69, 4.0, -0.5],
            [1.30, 4.0, -0.5],
            [0.69, 4.0, -0.9],
            [1.30, 4.0, -0.9],
        ])

        self.z = np.zeros((0, 1))
        self.visible_tag_ids = np.array([], dtype=int)

        self.sensor_offset_body = np.array([0.2, 0.0, 0.1])
        self.R_map_body = np.eye(3)

        self.initialized_from_vision = False

        self.position_pub = self.create_publisher(
            msg_type=PoseStamped,
            topic='position_estimate',
            qos_profile=1,
        )

        self.ranges_sub = self.create_subscription(
            msg_type=RangeMeasurementArray,
            topic='ranges',
            callback=self.on_ranges,
            qos_profile=qos,
        )

        self.vision_pose_sub = self.create_subscription(
            msg_type=PoseWithCovarianceStamped,
            topic='vision_pose_cov',
            callback=self.on_vision_pose,
            qos_profile=qos,
        )

        self.process_update_timer = self.create_timer(
            1.0 / 50.0,
            self.on_prediction_step_timer,
        )

    def init_params(self):
        self.declare_parameters(
            namespace='',
            parameters=[
                ('range_noise_stddev', 0.1),
                ('process_noise_position_stddev', 0.1),
                ('initialize_from_vision', True),
            ],
        )

        self.range_noise_stddev = (
            self.get_parameter('range_noise_stddev').value)
        self.process_noise_position_stddev = (
            self.get_parameter('process_noise_position_stddev').value)
        self.initialize_from_vision = (
            self.get_parameter('initialize_from_vision').value)

        self.get_logger().info(f'range_noise_stddev={self.range_noise_stddev}')
        self.get_logger().info(f'process_noise_position_stddev='
                               f'{self.process_noise_position_stddev}')
        self.get_logger().info(
            f'initialize_from_vision={self.initialize_from_vision}')

    def on_params_changed(self, params):
        for param in params:
            self.get_logger().info(f'Try to set [{param.name}] = {param.value}')

            if param.name == 'range_noise_stddev':
                if param.value <= 0.0:
                    return SetParametersResult(
                        successful=False,
                        reason='range_noise_stddev must be positive',
                    )
                self.range_noise_stddev = param.value

            elif param.name == 'process_noise_position_stddev':
                if param.value <= 0.0:
                    return SetParametersResult(
                        successful=False,
                        reason='process_noise_position_stddev must be positive',
                    )
                self.process_noise_position_stddev = param.value
                self.Q = (self.process_noise_position_stddev**2) * np.eye(
                    self.num_states)

            elif param.name == 'initialize_from_vision':
                self.initialize_from_vision = param.value

        return SetParametersResult(successful=True, reason='Parameter set')

    def on_ranges(self, ranges_msg: RangeMeasurementArray) -> None:
        if len(ranges_msg.measurements) == 0:
            return

        z_list = []
        tag_id_list = []

        for measurement in ranges_msg.measurements:
            tag_id = int(measurement.id)
            measured_range = float(measurement.range)

            if tag_id < 0 or tag_id >= len(self.tag_poses):
                continue

            if measured_range <= 0.0 or not np.isfinite(measured_range):
                continue

            tag_id_list.append(tag_id)
            z_list.append(measured_range)

        if len(z_list) == 0:
            return

        self.z = np.array(z_list).reshape((-1, 1))
        self.visible_tag_ids = np.array(tag_id_list, dtype=int)

        now = self.get_clock().now()
        dt = (now - self.time_last_prediction).nanoseconds * 1e-9

        self.prediction(dt)
        self.time_last_prediction = now

        self.measurement_update()

    def on_vision_pose(self, msg: PoseWithCovarianceStamped):
        q = msg.pose.pose.orientation

        # This is only used for the sensor offset rotation.
        _, _, _ = euler_from_quaternion([q.x, q.y, q.z, q.w])

        T = quaternion_matrix([q.x, q.y, q.z, q.w])
        self.R_map_body = T[0:3, 0:3]

        if self.initialize_from_vision and not self.initialized_from_vision:
            self.state[0, 0] = msg.pose.pose.position.x
            self.state[1, 0] = msg.pose.pose.position.y
            self.state[2, 0] = msg.pose.pose.position.z

            self.P = 0.05 * np.eye(self.num_states)
            self.initialized_from_vision = True

            self.get_logger().info(
                'Kalman filter initialized from vision_pose_cov')

    def on_prediction_step_timer(self):
        now = self.get_clock().now()
        dt = (now - self.time_last_prediction).nanoseconds * 1e-9

        self.prediction(dt)
        self.time_last_prediction = now

        self.publish_pose_msg(state=np.copy(self.state), now=now)

    def measurement_update(self):
        vehicle_position = np.copy(self.state[0:3, 0])

        sensor_position = (vehicle_position +
                           self.R_map_body @ self.sensor_offset_body)

        z = self.z
        tag_ids = self.visible_tag_ids
        num_measurements = z.shape[0]

        if num_measurements == 0:
            return

        z_pred = np.zeros((num_measurements, 1))
        H = np.zeros((num_measurements, self.num_states))

        for i, tag_id in enumerate(tag_ids):
            tag_position = self.tag_poses[tag_id]

            diff = sensor_position - tag_position
            predicted_range = np.linalg.norm(diff)

            if predicted_range < 1e-6:
                predicted_range = 1e-6

            z_pred[i, 0] = predicted_range

            # Since the state is vehicle position and sensor_position =
            # vehicle_position + fixed rotated offset, d(sensor_position)/dx = I.
            H[i, 0:3] = diff / predicted_range

        R = (self.range_noise_stddev**2) * np.eye(num_measurements)

        innovation = z - z_pred

        S = H @ self.P @ H.T + R

        try:
            K = self.P @ H.T @ np.linalg.solve(
                S,
                np.eye(num_measurements),
            )
        except np.linalg.LinAlgError:
            self.get_logger().warn(
                'Singular innovation covariance S, skipping update')
            return

        self.state = self.state + K @ innovation

        I = np.eye(self.num_states)

        # Joseph-form covariance update: numerically safer.
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T

        self.P = 0.5 * (self.P + self.P.T)

    def prediction(self, dt: float):
        if dt <= 0.0 or not np.isfinite(dt):
            return

        A = np.eye(self.num_states)

        self.state = A @ self.state

        Q_dt = self.Q * dt

        self.P = A @ self.P @ A.T + Q_dt

        self.P = 0.5 * (self.P + self.P.T)

    def publish_pose_msg(self, state: np.ndarray, now: rclpy.time.Time) -> None:
        msg = PoseStamped()

        msg.header.stamp = now.to_msg()
        msg.header.frame_id = 'map'

        msg.pose.position.x = float(state[0, 0])
        msg.pose.position.y = float(state[1, 0])
        msg.pose.position.z = float(state[2, 0])

        msg.pose.orientation.w = 1.0

        self.get_logger().info(
            f"Estimated Position -> X: {msg.pose.position.x:.2f} m, "
            f"Y: {msg.pose.position.y:.2f} m, "
            f"Z: {msg.pose.position.z:.2f} m",
            throttle_duration_sec=0.6,
        )

        self.position_pub.publish(msg)


def main():
    rclpy.init()
    node = PositionKalmanFilter()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

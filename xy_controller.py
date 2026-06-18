#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from hippo_control_msgs.msg import ActuatorSetpoint
from tf_transformations import euler_from_quaternion


class PositionController(Node):

    def __init__(self):
        super().__init__('position_controller')

        self.get_logger().info(
            'Position controller using EKF position + vision yaw started')

        self.current_yaw = 0.0

        self.create_subscription(
            PoseStamped,
            'position_estimate',
            self.on_position_estimate,
            1,
        )

        self.create_subscription(
            PoseWithCovarianceStamped,
            'vision_pose_cov',
            self.on_vision_pose,
            1,
        )

        self.cmd_pub = self.create_publisher(
            ActuatorSetpoint,
            'thrust_setpoint',
            1,
        )

        self.waypoints = [
            (0.7, 1.6, -0.6),
            (1.5, 1.6, -0.6),
            (1.5, 0.8, -0.6),
            (0.7, 0.8, -0.6),
        ]
        self.wp_index = 0

        self.kp_xy = 0.20
        self.kp_z = 0.18

        self.max_xy = 0.30
        self.max_z = 0.25

        self.z_bias = -0.09

        self.waypoint_radius = 0.15

        self.z_min = -0.85
        self.z_max = -0.35

    def clamp(self, value: float, limit: float) -> float:
        return max(-limit, min(limit, value))

    def on_vision_pose(self, msg: PoseWithCovarianceStamped):
        q = msg.pose.pose.orientation
        _, _, self.current_yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])

    def on_position_estimate(self, msg: PoseStamped):
        x = msg.pose.position.x
        y = msg.pose.position.y
        z = msg.pose.position.z

        yaw = self.current_yaw

        tx, ty, tz = self.waypoints[self.wp_index]

        # keep target depth away from top/bottom
        tz = max(self.z_min, min(self.z_max, tz))

        ex = tx - x
        ey = ty - y
        ez = tz - z

        dist = math.sqrt(ex**2 + ey**2 + ez**2)

        if dist < self.waypoint_radius:
            self.wp_index = (self.wp_index + 1) % len(self.waypoints)
            self.get_logger().info(f'Switching to waypoint {self.wp_index}')
            return

        vx_map = self.kp_xy * ex
        vy_map = self.kp_xy * ey

        vx_map = self.clamp(vx_map, self.max_xy)
        vy_map = self.clamp(vy_map, self.max_xy)

        vx_body = math.cos(yaw) * vx_map + math.sin(yaw) * vy_map
        vy_body = -math.sin(yaw) * vx_map + math.cos(yaw) * vy_map

        vx_body = self.clamp(vx_body, self.max_xy)
        vy_body = self.clamp(vy_body, self.max_xy)

        if abs(ez) < 0.05:
            vz = 0.0
        else:
            vz = self.kp_z * ez

        vz = self.clamp(vz, self.max_z)

        z_cmd = self.z_bias + vz
        z_cmd = self.clamp(z_cmd, self.max_z)

        msg_out = ActuatorSetpoint()
        msg_out.header.stamp = msg.header.stamp

        msg_out.ignore_x = False
        msg_out.ignore_y = False
        msg_out.ignore_z = False

        msg_out.x = float(vx_body)
        msg_out.y = float(vy_body)
        msg_out.z = float(z_cmd)

        self.get_logger().info(
            f'wp={self.wp_index}, '
            f'ekf_pos=({x:.2f}, {y:.2f}, {z:.2f}), '
            f'target=({tx:.2f}, {ty:.2f}, {tz:.2f}), '
            f'yaw={yaw:.2f}, '
            f'pub=({msg_out.x:.2f}, {msg_out.y:.2f}, {msg_out.z:.2f})',
            throttle_duration_sec=0.5,
        )

        self.cmd_pub.publish(msg_out)


def main():
    rclpy.init()
    node = PositionController()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

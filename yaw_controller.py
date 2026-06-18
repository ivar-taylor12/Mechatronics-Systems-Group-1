#!/usr/bin/env python3

import math

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from hippo_control_msgs.msg import ActuatorSetpoint
from hippo_msgs.msg import Float64Stamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from tf_transformations import euler_from_quaternion


class YawController(Node):

    def __init__(self):
        super().__init__(node_name='yaw_controller')

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.declare_parameters(
            namespace='',
            parameters=[
                ('p_gain', 0.5),
                ('max_torque', 0.6),
                ('yaw_setpoint', math.pi / 2.0),
            ],
        )

        self.p_gain = self.get_parameter('p_gain').value
        self.max_torque = self.get_parameter('max_torque').value
        self.setpoint = self.wrap_pi(self.get_parameter('yaw_setpoint').value)

        self.add_on_set_parameters_callback(self.on_params_changed)

        self.vision_pose_sub = self.create_subscription(
            msg_type=PoseWithCovarianceStamped,
            topic='vision_pose_cov',
            callback=self.on_vision_pose,
            qos_profile=qos,
        )

        self.setpoint_sub = self.create_subscription(
            msg_type=Float64Stamped,
            topic='~/setpoint',
            callback=self.on_setpoint,
            qos_profile=qos,
        )

        self.torque_pub = self.create_publisher(
            msg_type=ActuatorSetpoint,
            topic='torque_setpoint',
            qos_profile=1,
        )

        self.get_logger().info(f'Yaw controller started: p_gain={self.p_gain}, '
                               f'max_torque={self.max_torque}, '
                               f'yaw_setpoint={self.setpoint}')

    def on_params_changed(self, params):
        for param in params:
            if param.name == 'p_gain':
                if param.value < 0.0:
                    return SetParametersResult(
                        successful=False,
                        reason='p_gain must be non-negative',
                    )
                self.p_gain = param.value

            elif param.name == 'max_torque':
                if param.value <= 0.0:
                    return SetParametersResult(
                        successful=False,
                        reason='max_torque must be positive',
                    )
                self.max_torque = param.value

            elif param.name == 'yaw_setpoint':
                self.setpoint = self.wrap_pi(param.value)

        return SetParametersResult(successful=True)

    def wrap_pi(self, value: float) -> float:
        return math.atan2(math.sin(value), math.cos(value))

    def saturate(self, value: float, limit: float) -> float:
        return max(min(value, limit), -limit)

    def on_setpoint(self, msg: Float64Stamped):
        self.setpoint = self.wrap_pi(msg.data)

    def on_vision_pose(self, msg: PoseWithCovarianceStamped):
        q = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])

        control_output = self.compute_control_output(yaw)

        timestamp = rclpy.time.Time.from_msg(msg.header.stamp)
        self.publish_control_output(control_output, timestamp)

    def compute_control_output(self, yaw: float) -> float:
        error = self.wrap_pi(self.setpoint - yaw)

        control_output = self.p_gain * error
        control_output = self.saturate(control_output, self.max_torque)

        return control_output

    def publish_control_output(
        self,
        control_output: float,
        timestamp: rclpy.time.Time,
    ):
        msg = ActuatorSetpoint()
        msg.header.stamp = timestamp.to_msg()

        msg.ignore_x = True
        msg.ignore_y = True
        msg.ignore_z = False

        msg.z = float(control_output)

        self.torque_pub.publish(msg)


def main():
    rclpy.init()
    node = YawController()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

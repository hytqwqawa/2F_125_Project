#!/usr/bin/env python3
# coding=utf-8

import math
import time
import rospy
from geometry_msgs.msg import Twist, PoseStamped
from tf.transformations import euler_from_quaternion


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, limit):
    return max(-limit, min(value, limit))


class FixedPoseArrivalNode(object):
    def __init__(self):
        rospy.init_node('fixed_pose_arrival', anonymous=True)

        self.pose_topic = rospy.get_param('~pose_topic', '/vrpn_client_node/car1/pose')
        self.cmd_vel_topic = rospy.get_param('~cmd_vel_topic', '/car1/cmd_vel')

        # Target pose in the motion-capture world frame.
        self.goal_x = float(rospy.get_param('~goal_x', 3.5))
        self.goal_y = float(rospy.get_param('~goal_y', -1.8))
        self.goal_yaw_deg = float(rospy.get_param('~goal_yaw_deg', 90.0))
        self.goal_yaw = normalize_angle(math.radians(self.goal_yaw_deg))

        self.pos_tolerance = float(rospy.get_param('~pos_tolerance', 0.05))
        self.yaw_tolerance = float(rospy.get_param('~yaw_tolerance', 0.05))  # rad
        self.max_lin = float(rospy.get_param('~max_lin', 0.20))
        self.max_lat = float(rospy.get_param('~max_lat', 0.20))
        self.max_ang = float(rospy.get_param('~max_ang', 0.35))
        self.kp_linear = float(rospy.get_param('~kp_linear', 0.8))
        self.kp_yaw = float(rospy.get_param('~kp_yaw', 1.2))
        self.hold_time = float(rospy.get_param('~hold_time', 0.3))
        self.pose_timeout = float(rospy.get_param('~pose_timeout', 0.5))

        positive_params = (self.pos_tolerance, self.yaw_tolerance,
                           self.max_lin, self.max_lat, self.max_ang,
                           self.kp_linear, self.kp_yaw, self.pose_timeout)
        if any(not math.isfinite(p) or p <= 0 for p in positive_params):
            raise ValueError('Control limits, gains and tolerances must be positive and finite.')
        if not math.isfinite(self.hold_time) or self.hold_time < 0:
            raise ValueError('hold_time must be nonnegative and finite.')
        if not all(math.isfinite(p) for p in (self.goal_x, self.goal_y, self.goal_yaw_deg)):
            raise ValueError('Goal pose must be finite.')

        # Store a complete pose sample atomically.
        self.pose_sample = None
        self.reached_since = None
        self.vel_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)
        self.pose_sub = rospy.Subscriber(self.pose_topic, PoseStamped,
                                         self.pose_callback, queue_size=1)
        rospy.on_shutdown(self.stop_robot)

        rospy.loginfo('Goal: x=%.3f m, y=%.3f m, yaw=%.1f deg',
                      self.goal_x, self.goal_y, self.goal_yaw_deg)
        rospy.loginfo('pose_topic=%s, cmd_vel_topic=%s',
                      self.pose_topic, self.cmd_vel_topic)

    def pose_callback(self, msg):
        pos = msg.pose.position
        q = msg.pose.orientation
        quat = (q.x, q.y, q.z, q.w)
        if not all(math.isfinite(v) for v in (pos.x, pos.y) + quat):
            return
        norm = math.sqrt(sum(v * v for v in quat))
        if norm < 1e-8:
            return
        _, _, yaw = euler_from_quaternion([v / norm for v in quat])
        self.pose_sample = (pos.x, pos.y, yaw, time.monotonic())

    def compute_cmd(self, sample):
        x, y, yaw, _ = sample
        dx = self.goal_x - x
        dy = self.goal_y - y
        distance = math.hypot(dx, dy)
        yaw_err = normalize_angle(self.goal_yaw - yaw)

        cmd = Twist()
        position_ok = distance <= self.pos_tolerance
        yaw_ok = abs(yaw_err) <= self.yaw_tolerance

        # Translation: world-frame velocity -> body-frame velocity.
        if not position_ok:
            speed = min(self.kp_linear * distance, self.max_lin, self.max_lat)
            vx_world = speed * dx / distance
            vy_world = speed * dy / distance
            cmd.linear.x = math.cos(yaw) * vx_world + math.sin(yaw) * vy_world
            cmd.linear.y = -math.sin(yaw) * vx_world + math.cos(yaw) * vy_world

        # Rotation: track the specified yaw concurrently.
        if not yaw_ok:
            cmd.angular.z = clamp(self.kp_yaw * yaw_err, self.max_ang)

        return cmd, distance, yaw_err, position_ok and yaw_ok

    def spin(self):
        rate = rospy.Rate(20)
        try:
            while not rospy.is_shutdown():
                sample = self.pose_sample
                if sample is None:
                    self.stop_robot()
                    rospy.loginfo_throttle(2.0, 'Waiting for valid mocap pose...')
                    rate.sleep()
                    continue

                if time.monotonic() - sample[3] > self.pose_timeout:
                    rospy.logerr('Mocap pose timeout. Stopping and exiting.')
                    break

                cmd, distance, yaw_err, pose_ok = self.compute_cmd(sample)
                self.vel_pub.publish(cmd)

                rospy.loginfo_throttle(1.0, 'Position error: %.3f m, yaw error: %.2f deg',
                                       distance, math.degrees(yaw_err))

                if pose_ok:
                    if self.reached_since is None:
                        self.reached_since = time.monotonic()
                    if time.monotonic() - self.reached_since >= self.hold_time:
                        rospy.loginfo('Goal pose reached. Stopping and exiting.')
                        break
                else:
                    self.reached_since = None

                rate.sleep()
        finally:
            self.stop_robot()
            # Repeat the zero command briefly before a normal process exit.
            if not rospy.is_shutdown():
                for _ in range(3):
                    time.sleep(0.05)
                    self.stop_robot()

    def stop_robot(self):
        try:
            self.vel_pub.publish(Twist())
        except rospy.ROSException:
            pass


if __name__ == '__main__':
    try:
        FixedPoseArrivalNode().spin()
    except rospy.ROSInterruptException:
        pass

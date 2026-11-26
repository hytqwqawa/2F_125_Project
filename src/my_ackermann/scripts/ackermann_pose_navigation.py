#!/usr/bin/env python3
# coding: utf-8
"""ROS1 Ackermann pose navigation (single file).

Reach (x_f, y_f, yaw_f) and STOP only after position AND heading are correct.
The terminal heading is enforced by the tangent of an online-generated
geometric Bezier path (not by rotating in place). The path is tracked by
closed-loop lateral / heading feedback with bounded curvature.

Important: /cmd_vel angular.z normally means yaw rate in rad/s.  Only set
~angular_cmd_is_steering=true if your low-level driver interprets it as a
front-wheel steering angle (rad). Adjust ~wheelbase accordingly.
"""

import math
import rospy
import tf
from geometry_msgs.msg import PoseStamped, Twist


# ---------- Set the desired terminal POSE here ----------
TARGET_X = -2.05                # m
TARGET_Y = -1.7                 # m
TARGET_YAW_DEG = 76           # deg, counterclockwise from +x
# ------------------------------------------------------


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def bezier_eval(c, t):
    """Cubic Bezier: (x,y,tangent heading, path curvature), or None."""
    p0, p1, p2, p3 = c
    b = 1.0 - t
    x = (b**3*p0[0] + 3*b*b*t*p1[0] + 3*b*t*t*p2[0] + t**3*p3[0])
    y = (b**3*p0[1] + 3*b*b*t*p1[1] + 3*b*t*t*p2[1] + t**3*p3[1])
    dx = 3*(b*b*(p1[0]-p0[0]) + 2*b*t*(p2[0]-p1[0]) + t*t*(p3[0]-p2[0]))
    dy = 3*(b*b*(p1[1]-p0[1]) + 2*b*t*(p2[1]-p1[1]) + t*t*(p3[1]-p2[1]))
    ddx = 6*(b*(p2[0]-2*p1[0]+p0[0]) + t*(p3[0]-2*p2[0]+p1[0]))
    ddy = 6*(b*(p2[1]-2*p1[1]+p0[1]) + t*(p3[1]-2*p2[1]+p1[1]))
    norm_sq = dx*dx + dy*dy
    if norm_sq < 1e-10:
        return None  # cusp / degenerate tangent
    curvature = (dx*ddy - dy*ddx)/(norm_sq**1.5)
    return (x, y, math.atan2(dy, dx), curvature)


class AckermannPoseNavigation:
    def __init__(self):
        rospy.init_node('navigation_to_terminal_pose', anonymous=True)

        self.target_x = float(rospy.get_param('~target_x', TARGET_X))
        self.target_y = float(rospy.get_param('~target_y', TARGET_Y))
        self.target_yaw = math.radians(float(rospy.get_param('~target_yaw_deg', TARGET_YAW_DEG)))

        self.pose_topic = rospy.get_param('~pose_topic', '/vrpn_client_node/car1/pose')
        self.cmd_topic = rospy.get_param('~cmd_topic', '/car1/cmd_vel')
        self.bound_x_min = float(rospy.get_param('~bound_x_min', -2.3))
        self.bound_x_max = float(rospy.get_param('~bound_x_max', 3.6))
        self.bound_y_min = float(rospy.get_param('~bound_y_min', -1.9))
        self.bound_y_max = float(rospy.get_param('~bound_y_max', 1.7))
        self.safety_margin = float(rospy.get_param('~safety_margin', 0.08))
        self.predict_time = float(rospy.get_param('~boundary_predict_time', 0.35))

        self.cruise_speed = float(rospy.get_param('~cruise_speed', 0.50))
        self.min_speed = float(rospy.get_param('~min_speed', 0.15))
        self.slow_gain = float(rospy.get_param('~slow_gain', 0.70))
        self.k_heading = float(rospy.get_param('~k_heading', 3.0))
        self.k_lateral = float(rospy.get_param('~k_lateral', 2.7))
        self.max_curvature = float(rospy.get_param('~max_curvature', 1.65))  # 1/m
        self.max_angular = float(rospy.get_param('~max_angular', 1.60))  # yaw rate rad/s
        self.wheelbase = float(rospy.get_param('~wheelbase', 0.28))
        self.max_steering_deg = float(rospy.get_param('~max_steering_deg', 30.0))
        self.angular_cmd_is_steering = bool(rospy.get_param('~angular_cmd_is_steering', False))
        self.allow_reverse = bool(rospy.get_param('~allow_reverse', True))
        self.pose_offset_x = float(rospy.get_param('~pose_offset_x', 0.0))

        self.position_tolerance = float(rospy.get_param('~position_tolerance', 0.03))
        self.yaw_tolerance = math.radians(float(rospy.get_param('~yaw_tolerance_deg', 2.0)))
        self.pose_timeout = float(rospy.get_param('~pose_timeout', 0.5))
        self.settle_time = float(rospy.get_param('~settle_time', 0.35))
        self.max_run_time = float(rospy.get_param('~max_run_time', 120.0))
        self.max_replans = int(rospy.get_param('~max_replans', 2))
        self.boundary_margin_path = self.safety_margin + float(rospy.get_param('~extra_path_margin', 0.0))

        if (self.cruise_speed <= 0 or self.min_speed <= 0 or self.slow_gain <= 0 or
                self.wheelbase <= 0 or self.max_curvature <= 0 or self.max_angular <= 0 or
                self.position_tolerance <= 0 or self.pose_timeout <= 0 or
                self.settle_time < 0 or self.max_run_time <= 0 or not (0 < self.max_steering_deg < 89)):
            raise ValueError('Velocity, wheelbase, curvature limits and tolerances must be positive')
        self.min_speed = min(self.min_speed, self.cruise_speed)
        steering_kmax = math.tan(math.radians(self.max_steering_deg))/self.wheelbase
        self.max_curvature = min(self.max_curvature, steering_kmax)

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.last_pose_time = None
        self.pose_ready = False
        self.direction = 1
        self.path = None
        self.path_length = 0.0
        self.path_index = 0
        self.replans = 0

        self.cmd_pub = rospy.Publisher(self.cmd_topic, Twist, queue_size=10)
        rospy.Subscriber(self.pose_topic, PoseStamped, self.pose_callback, queue_size=1)
        self.rate = rospy.Rate(50)
        rospy.on_shutdown(self.stop)
        rospy.loginfo('Terminal pose: x=%.3f, y=%.3f, yaw=%.2f deg',
                      self.target_x, self.target_y, math.degrees(self.target_yaw))
        rospy.loginfo('pose=%s, cmd=%s, angular_is_steering=%s',
                      self.pose_topic, self.cmd_topic, str(self.angular_cmd_is_steering))

    def pose_callback(self, msg):
        q = (msg.pose.orientation.x, msg.pose.orientation.y,
             msg.pose.orientation.z, msg.pose.orientation.w)
        _, _, yaw = tf.transformations.euler_from_quaternion(q)
        self.current_yaw = yaw
        self.current_x = msg.pose.position.x + self.pose_offset_x*math.cos(yaw)
        self.current_y = msg.pose.position.y + self.pose_offset_x*math.sin(yaw)
        self.last_pose_time = rospy.Time.now()
        self.pose_ready = True

    def inside_safe_area(self, x, y, margin=None):
        if margin is None:
            margin = self.safety_margin
        return (self.bound_x_min+margin <= x <= self.bound_x_max-margin and
                self.bound_y_min+margin <= y <= self.bound_y_max-margin)

    def pose_error(self):
        return (math.hypot(self.target_x-self.current_x, self.target_y-self.current_y),
                abs(wrap_angle(self.target_yaw-self.current_yaw)))

    def _candidate_lengths(self, range_m, dense=False):
        """Handle lengths for the cubic Bezier (metres).

        The fast pass preserves the previous search. The fallback adds
        shorter/longer and asymmetric handle-length combinations. All
        physical safety and curvature checks are still mandatory.
        """
        if not dense:
            values = (
                max(.35, .18*range_m), max(.50, .25*range_m),
                max(.75, .35*range_m), max(1.0, .48*range_m),
                max(1.35, .65*range_m), max(1.7, .85*range_m),
                max(2.25, 1.1*range_m), max(3.0, 1.4*range_m))
        else:
            values = (0.15, 0.22, 0.30, 0.38, 0.48, 0.65, 0.90,
                      1.20, 1.60, 2.10, 2.80, 3.60, 4.60,
                      .13*range_m, .20*range_m, .30*range_m,
                      .45*range_m, .60*range_m, .80*range_m,
                      1.0*range_m, 1.2*range_m, 1.6*range_m)
        return sorted(set(round(v, 3) for v in values if v >= .10))

    def _search_bezier(self, x, y, yaw, dense=False):
        """Return best cubic candidate and rejection statistics.

        A candidate must satisfy the entire bounded-curvature and
        workspace certificate; no direct-to-goal shortcut is substituted.
        """
        R = math.hypot(self.target_x-x, self.target_y-y)
        lengths = self._candidate_lengths(R, dense)
        n_samples = 301 if dense else 221
        curvature_allowance = (0.95 if dense else 0.92)*self.max_curvature
        directions = (1, -1) if self.allow_reverse else (1,)
        best = None
        stats = {'tested': 0, 'boundary': 0, 'curvature': 0,
                 'degenerate': 0, 'accepted': 0}

        for direction in directions:
            start_angle = yaw + (math.pi if direction < 0 else 0)
            final_angle = self.target_yaw + (math.pi if direction < 0 else 0)
            ds = (math.cos(start_angle), math.sin(start_angle))
            df = (math.cos(final_angle), math.sin(final_angle))
            for d0 in lengths:
                p1 = (x+d0*ds[0], y+d0*ds[1])
                for d1 in lengths:
                    stats['tested'] += 1
                    control = ((x, y), p1,
                               (self.target_x-d1*df[0],
                                self.target_y-d1*df[1]),
                               (self.target_x, self.target_y))
                    samples = []
                    length = 0.0
                    kpeak = 0.0
                    previous = None
                    reason = None
                    for i in range(n_samples):
                        point = bezier_eval(control, i/float(n_samples-1))
                        if point is None:
                            reason = 'degenerate'
                            break
                        if not self.inside_safe_area(point[0], point[1],
                                                     self.boundary_margin_path):
                            reason = 'boundary'
                            break
                        kpeak = max(kpeak, abs(point[3]))
                        if kpeak > curvature_allowance:
                            reason = 'curvature'
                            break
                        if previous is not None:
                            length += math.hypot(point[0]-previous[0],
                                                 point[1]-previous[1])
                        samples.append((point[0], point[1], point[2],
                                        point[3], length))
                        previous = point
                    if reason:
                        stats[reason] += 1
                        continue
                    stats['accepted'] += 1
                    score = (length + (0.70 if direction < 0 else 0.0) +
                             0.15*kpeak + 0.04*(d0+d1))
                    if best is None or score < best[0]:
                        best = (score, direction, samples, length, kpeak)
        return best, stats

    def plan_path(self):
        """Find a single-piece bounded-curvature pose path.

        A failed search means that this specific cubic-Bezier template
        cannot certify a path, NOT that the physical pose is unreachable.
        """
        x, y, yaw = self.current_x, self.current_y, self.current_yaw
        best, quick = self._search_bezier(x, y, yaw, dense=False)
        mode = 'fast'
        if best is None:
            rospy.logwarn('Fast pose-path search failed (%d candidates). '
                          'Trying expanded handle lengths.', quick['tested'])
            best, details = self._search_bezier(x, y, yaw, dense=True)
            mode = 'expanded'
            if best is None:
                R = math.hypot(self.target_x-x, self.target_y-y)
                yaw_err = math.degrees(abs(wrap_angle(self.target_yaw-yaw)))
                rospy.logerr(
                    'No feasible single-Bezier pose path. '
                    'start=(%.3f, %.3f, %.1f deg), goal=(%.3f, %.3f, %.1f deg), '
                    'distance=%.3f m, yaw error=%.1f deg, max_curvature=%.3f 1/m. '
                    'Expanded: tested=%d, boundary=%d, curvature=%d, '
                    'degenerate=%d. Vehicle remains STOPPED.',
                    x, y, math.degrees(yaw), self.target_x, self.target_y,
                    math.degrees(self.target_yaw), R, yaw_err,
                    self.max_curvature, details['tested'], details['boundary'],
                    details['curvature'], details['degenerate'])
                return False

        _, self.direction, self.path, self.path_length, kpeak = best
        self.path_index = 0
        rospy.loginfo(
            'Pose path admitted (%s search): %s, length=%.2f m, '
            'peak curvature=%.3f 1/m', mode,
            'reverse' if self.direction < 0 else 'forward',
            self.path_length, kpeak)
        return True

    def compute_cmd(self):
        """Closed-loop path feedback; returns (Twist, cross_track, heading_error, remaining)."""
        # Search locally on the path to prevent jumps between nearby path branches.
        lo = max(0,self.path_index-10)
        hi = min(len(self.path),self.path_index+42)
        idx = min(range(lo,hi), key=lambda j:
                  (self.current_x-self.path[j][0])**2 + (self.current_y-self.path[j][1])**2)
        self.path_index = max(self.path_index,idx)
        px,py,path_heading,kappa_path,s = self.path[idx]
        cross_track = -(self.current_x-px)*math.sin(path_heading) + (self.current_y-py)*math.cos(path_heading)
        motion_yaw = self.current_yaw + (math.pi if self.direction < 0 else 0)
        heading_error = wrap_angle(motion_yaw-path_heading)
        kappa_motion = kappa_path - self.k_heading*math.sin(heading_error) - self.k_lateral*cross_track
        kappa_motion = clamp(kappa_motion,-self.max_curvature,self.max_curvature)

        remaining = max(0.0,self.path_length-s)
        dist,_ = self.pose_error()
        speed = clamp(self.slow_gain*max(remaining,dist),self.min_speed,self.cruise_speed)
        # Physical yaw-rate constraint (also applied in steering-angle mode).
        speed = min(speed,self.max_angular/max(abs(kappa_motion),1e-6))
        v = self.direction*speed
        kappa_body = self.direction*kappa_motion
        omega = v*kappa_body
        cmd = Twist()
        cmd.linear.x = v
        if self.angular_cmd_is_steering:
            cmd.angular.z = math.atan(self.wheelbase*kappa_body)
        else:
            cmd.angular.z = omega
        return cmd,abs(cross_track),abs(heading_error),remaining,omega

    def predict_touch_boundary(self,v,omega):
        # Do not predict movement beyond the instant where the terminal
        # pose checker would command STOP. This matters near the arena edge.
        horizon = self.predict_time
        dist,_ = self.pose_error()
        if dist > 1e-6:
            ux = (self.target_x-self.current_x)/dist
            uy = (self.target_y-self.current_y)/dist
            progress_speed = v*(math.cos(self.current_yaw)*ux + math.sin(self.current_yaw)*uy)
            if progress_speed > 1e-4:
                time_to_position_tolerance = max(0.0,dist-self.position_tolerance)/progress_speed
                horizon = min(horizon,max(0.08,time_to_position_tolerance+0.04))
        dt = horizon/12.0
        x,y,yaw = self.current_x,self.current_y,self.current_yaw
        for _ in range(12):
            x += v*math.cos(yaw)*dt
            y += v*math.sin(yaw)*dt
            yaw += omega*dt
            if not self.inside_safe_area(x,y):
                return True
        return False

    def stop(self):
        cmd = Twist()
        for _ in range(4):
            try:
                self.cmd_pub.publish(cmd)
                rospy.sleep(0.02)
            except rospy.ROSInterruptException:
                break

    def run(self):
        rospy.loginfo('Waiting for mocap pose...')
        try:
            first = rospy.wait_for_message(self.pose_topic,PoseStamped,timeout=5.0)
            self.pose_callback(first)
        except rospy.ROSException:
            rospy.logerr('No VRPN pose within 5 s; stop.')
            self.stop()
            return
        if not self.inside_safe_area(self.target_x,self.target_y,self.boundary_margin_path):
            rospy.logerr('Target violates boundary safety margin.')
            self.stop()
            return
        if not self.inside_safe_area(self.current_x,self.current_y,self.boundary_margin_path):
            rospy.logerr('Initial pose violates boundary safety margin.')
            self.stop()
            return
        dist,yaw_error = self.pose_error()
        if dist <= self.position_tolerance and yaw_error <= self.yaw_tolerance:
            rospy.loginfo('Already at terminal pose; stop.')
            self.stop()
            return
        if not self.plan_path():
            rospy.logerr('No path certified by the current single-Bezier family. Repositioning or a multi-maneuver planner may be required.')
            self.stop()
            return

        start_time = rospy.Time.now()
        settling_since = None
        while not rospy.is_shutdown():
            if (rospy.Time.now()-start_time).to_sec() > self.max_run_time:
                rospy.logerr('Navigation timeout before meeting both pose tolerances; STOP.')
                self.stop()
                break
            if (not self.pose_ready or self.last_pose_time is None or
                    (rospy.Time.now()-self.last_pose_time).to_sec() > self.pose_timeout):
                rospy.logerr('Pose stream timed out; STOP.')
                self.stop()
                break
            if not self.inside_safe_area(self.current_x,self.current_y):
                rospy.logerr('Safety boundary reached; STOP.')
                self.stop()
                break
            dist,yaw_error = self.pose_error()
            if dist <= self.position_tolerance and yaw_error <= self.yaw_tolerance:
                if settling_since is None:
                    self.stop()
                    settling_since = rospy.Time.now()
                    rospy.loginfo('Pose tolerance met; verifying %.2f s stationary hold...',
                                  self.settle_time)
                self.cmd_pub.publish(Twist())
                if (rospy.Time.now()-settling_since).to_sec() >= self.settle_time:
                    rospy.loginfo('POSE REACHED: (%.3f, %.3f, %.2f deg), err=%.3f m / %.2f deg. STOP.',
                                  self.current_x,self.current_y,math.degrees(self.current_yaw),
                                  dist,math.degrees(yaw_error))
                    self.stop()
                    break
                self.rate.sleep()
                continue
            if settling_since is not None:
                settling_since = None
                rospy.logwarn('Vehicle drifted outside pose tolerance; correction resumed.')

            cmd,cross_track,head_error,remain,omega = self.compute_cmd()
            # Replan only when clearly off-path, or when we reached the end
            # of the current path without satisfying both pose tolerances.
            need_replan = (cross_track > 0.30 or head_error > math.radians(25) or
                           remain < 0.025 and (dist > self.position_tolerance or yaw_error > self.yaw_tolerance))
            if need_replan:
                if self.replans >= self.max_replans:
                    rospy.logerr('Pose not attained; maximum replans exhausted. STOP (no false success).')
                    self.stop()
                    break
                self.stop()  # Do not drive while searching for a replacement.
                self.replans += 1
                if not self.plan_path():
                    rospy.logerr('No feasible recovery path; STOP.')
                    self.stop()
                    break
                continue
            if self.predict_touch_boundary(cmd.linear.x,omega):
                rospy.logwarn('Predicted boundary violation; STOP.')
                self.stop()
                break
            self.cmd_pub.publish(cmd)
            rospy.loginfo_throttle(0.5,
                'R=%.3f m, yaw_err=%.2f deg, v=%.3f, cmd_angular=%.3f, remaining_path=%.3f',
                dist,math.degrees(yaw_error),cmd.linear.x,cmd.angular.z,remain)
            self.rate.sleep()


if __name__ == '__main__':
    try:
        AckermannPoseNavigation().run()
    except rospy.ROSInterruptException:
        pass

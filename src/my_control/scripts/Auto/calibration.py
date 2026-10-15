#!/usr/bin/env python3
# coding: utf-8

"""
NanoCar ground-speed calibration for the Automatica phase-field experiments.

Purpose
-------
Calibrate the mapping

    cmd_vel.linear.x  -->  actual ground speed from NOKOV

before running the prescribed-horizon A1 experiment.

Recommended physical setup
--------------------------
    Place the car near x ~= 2.0 m, y ~= -1.5 m, yaw ~= 180 deg.
    The node drives straight toward decreasing x.

Measurement window
------------------
    Start measurement : decreasing-x crossing of x = +1.5 m
    End measurement   : decreasing-x crossing of x = -1.5 m

The car is commanded at a CONSTANT linear speed during both approach and
measurement. A mild y/yaw line-keeping loop acts only through angular velocity.

Default command for the second-stage calibration
------------------------------------------------
    speed_cmd = 0.413 m/s

The target physical ground speed remains 0.400 m/s.

Outputs
-------
1) Raw CSV in ~/nanocar_speed_cal_raw_YYYYmmdd_HHMMSS.csv
   Logged at 50 Hz and containing:
      - raw NOKOV pose
      - odometry speed and yaw rate
      - command speed/yaw rate
      - raw and filtered NOKOV-derived velocities
      - line/yaw errors
      - accumulated measurement distance
      - measurement state and elapsed time

2) Summary CSV in ~/nanocar_speed_cal_summary_YYYYmmdd_HHMMSS.csv
   Written after x=-1.5 m is crossed (or on clean shutdown if a run completed).
   It contains:
      - interpolated start/end crossing times
      - measurement duration
      - line-based average x speed
      - line-crossing average ground speed (PRIMARY)
      - trimmed linear-fit speed from NOKOV position (PRIMARY CROSS-CHECK)
      - path-length average speed (CROSS-CHECK)
      - instantaneous NOKOV derivative statistics (DIAGNOSTIC ONLY)
      - trimmed mean odometry speed
      - lateral/yaw tracking statistics
      - suggested feedforward scale and corrected command for 0.40 m/s ground speed

Primary calibration quantities
------------------------------
Use `v_line_x` as the primary estimate of actual vehicle ground speed. It is
computed from the two interpolated line crossings and is not affected by
NOKOV numerical differentiation. Use `v_fit_x` (linear regression of NOKOV
position versus time) and `v_path_xy` as independent cross-checks.

The instantaneous NOKOV derivative/EMA signals are retained in the raw CSV
for diagnostics only. They are NOT used to calculate the feedforward
correction because asynchronous callback timing can bias their arithmetic mean.

Example
-------
    chmod +x nanocar_speed_calibration.py
    rosrun <your_package> nanocar_speed_calibration.py

Optional ROS params
-------------------
    _speed_cmd:=0.413
    _target_ground_speed:=0.400
    _start_line_x:=1.5
    _end_line_x:=-1.5
    _line_y:=-1.5
    _heading_deg:=180.0

After one run, repeat at the same command at least twice. Use the reported
line-based corrected command. The target for acceptance is approximately
0.400 m/s from BOTH the line-crossing and position-fit estimates.
"""

import csv
import math
import os
from datetime import datetime
from collections import deque

import rospy
import tf
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64


class NanoCarSpeedCalibration:
    STATE_APPROACH = 'APPROACH'
    STATE_MEASURE = 'MEASURE'
    STATE_DONE = 'DONE'
    STATE_ABORT = 'ABORT'

    def __init__(self):
        rospy.init_node('nanocar_speed_calibration', anonymous=True)

        # ================================================================
        # 1) User-adjustable test definition
        # ================================================================
        self.speed_cmd = float(rospy.get_param('~speed_cmd', 0.413))
        self.target_ground_speed = float(
            rospy.get_param('~target_ground_speed', 0.40))

        self.start_line_x = float(rospy.get_param('~start_line_x', 1.50))
        self.end_line_x = float(rospy.get_param('~end_line_x', -1.50))
        self.line_y = float(rospy.get_param('~line_y', -1.50))
        self.heading_ref = math.radians(
            float(rospy.get_param('~heading_deg', 180.0)))

        # Straight-line controller. Only angular velocity is corrected.
        self.line_gain = float(rospy.get_param('~line_gain', 0.80))  # rad/m
        self.heading_gain = float(rospy.get_param('~heading_gain', 1.20))
        self.omega_max = float(rospy.get_param('~omega_max', 0.25))  # rad/s
        self.omega_slew_limit = float(
            rospy.get_param('~omega_slew_limit', 2.0))  # rad/s^2

        # Safety limits for a calibration run.
        self.max_abs_lateral_error = float(
            rospy.get_param('~max_abs_lateral_error', 0.45))  # m
        self.max_abs_heading_error = math.radians(
            float(rospy.get_param('~max_abs_heading_error_deg', 25.0)))
        self.measurement_timeout = float(
            rospy.get_param('~measurement_timeout', 12.0))  # s
        self.mocap_timeout = float(rospy.get_param('~mocap_timeout', 0.25))

        # Trim the beginning/end of the measurement for steady-speed averages.
        self.trim_time = float(rospy.get_param('~trim_time', 0.50))  # s

        # NOKOV derivative filtering.
        self.speed_ema_alpha = float(
            rospy.get_param('~speed_ema_alpha', 0.18))
        self.yaw_rate_ema_alpha = float(
            rospy.get_param('~yaw_rate_ema_alpha', 0.18))

        # ================================================================
        # 2) Live state
        # ================================================================
        self.current_x = float('nan')
        self.current_y = float('nan')
        self.current_yaw = float('nan')
        self.pose_received = False
        self.last_pose_arrival = None

        self.odom_speed = float('nan')
        self.odom_forward_x = float('nan')
        self.odom_yaw_rate = float('nan')
        self.odom_received = False

        # NOKOV finite-difference velocity estimates.
        self.prev_pose_x = None
        self.prev_pose_y = None
        self.prev_pose_yaw = None
        self.prev_pose_stamp_sec = None
        self.mocap_dt = float('nan')
        self.mocap_vx_raw = float('nan')
        self.mocap_vy_raw = float('nan')
        self.mocap_speed_raw = float('nan')
        self.mocap_forward_raw = float('nan')
        self.mocap_lateral_raw = float('nan')
        self.mocap_yaw_rate_raw = float('nan')
        self.mocap_speed_ema = float('nan')
        self.mocap_forward_ema = float('nan')
        self.mocap_yaw_rate_ema = float('nan')

        # Main-loop state.
        self.state = self.STATE_APPROACH
        self.last_loop_time = None
        self.last_omega_cmd = 0.0

        # Loop samples used for line-crossing interpolation.
        self.prev_loop_x = None
        self.prev_loop_y = None
        self.prev_loop_yaw = None
        self.prev_loop_time_sec = None

        # Exact/interpolated measurement boundaries.
        self.start_cross_time_sec = None
        self.start_cross_y = None
        self.start_cross_yaw = None
        self.end_cross_time_sec = None
        self.end_cross_y = None
        self.end_cross_yaw = None

        self.measure_start_ros = None
        self.measure_distance_xy = 0.0
        self.measure_prev_x = None
        self.measure_prev_y = None

        # Store compact measurement samples for summary statistics.
        self.measure_samples = []
        self.summary_written = False

        # ================================================================
        # 3) Data logging
        # ================================================================
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_dir = os.path.expanduser('~')
        self.raw_csv_path = os.path.join(
            log_dir, 'nanocar_speed_cal_raw_%s.csv' % stamp)
        self.summary_csv_path = os.path.join(
            log_dir, 'nanocar_speed_cal_summary_%s.csv' % stamp)

        self.raw_file = open(self.raw_csv_path, 'w')
        self.raw_writer = csv.writer(self.raw_file)
        self.raw_writer.writerow([
            'ros_time', 'state', 't_measure',
            'x', 'y', 'yaw_deg',
            'line_y_ref', 'lateral_error', 'heading_error_deg',
            'cmd_v', 'cmd_omega',
            'odom_speed', 'odom_forward_x', 'odom_yaw_rate',
            'mocap_dt', 'mocap_vx_raw', 'mocap_vy_raw',
            'mocap_speed_raw', 'mocap_forward_raw', 'mocap_lateral_raw',
            'mocap_yaw_rate_raw',
            'mocap_speed_ema', 'mocap_forward_ema', 'mocap_yaw_rate_ema',
            'distance_xy_measure',
            'start_line_x', 'end_line_x', 'target_ground_speed'
        ])
        self.raw_row_count = 0

        rospy.on_shutdown(self.shutdown_hook)

        # ================================================================
        # 4) ROS I/O: same topics as the A1 experiment
        # ================================================================
        rospy.Subscriber('/vrpn_client_node/car1/pose', PoseStamped,
                         self.pose_callback, queue_size=1)
        rospy.Subscriber('/car1/odom', Odometry,
                         self.odom_callback, queue_size=1)
        self.cmd_pub = rospy.Publisher('/car1/cmd_vel', Twist, queue_size=10)

        self.pubs = {
            'mocap_speed': rospy.Publisher('/speed_cal/mocap_speed', Float64, queue_size=10),
            'mocap_forward': rospy.Publisher('/speed_cal/mocap_forward', Float64, queue_size=10),
            'odom_speed': rospy.Publisher('/speed_cal/odom_speed', Float64, queue_size=10),
            'cmd_speed': rospy.Publisher('/speed_cal/cmd_speed', Float64, queue_size=10),
            'lateral_error': rospy.Publisher('/speed_cal/lateral_error', Float64, queue_size=10),
            'heading_error_deg': rospy.Publisher('/speed_cal/heading_error_deg', Float64, queue_size=10),
        }

        self.rate = rospy.Rate(50)

        rospy.loginfo('===========================================================')
        rospy.loginfo('NanoCar ground-speed calibration initialized')
        rospy.loginfo('Place car near x > %.2f m, y ~= %.2f m, yaw ~= %.1f deg',
                      self.start_line_x, self.line_y,
                      math.degrees(self.heading_ref))
        rospy.loginfo('Command speed: %.4f m/s | target ground speed: %.4f m/s',
                      self.speed_cmd, self.target_ground_speed)
        rospy.loginfo('Measurement: x=%.2f -> x=%.2f m (decreasing x)',
                      self.start_line_x, self.end_line_x)
        rospy.loginfo('Primary calibration estimator: interpolated line-crossing time')
        rospy.loginfo('NOKOV finite-difference velocity is logged for diagnostics only')
        rospy.loginfo('Raw CSV: %s', self.raw_csv_path)
        rospy.loginfo('Summary CSV: %s', self.summary_csv_path)
        rospy.loginfo('===========================================================')

    # ------------------------------------------------------------------
    # Utility functions
    # ------------------------------------------------------------------
    @staticmethod
    def normalize_angle(a):
        return math.atan2(math.sin(a), math.cos(a))

    @staticmethod
    def sat(x, lo, hi):
        return min(max(x, lo), hi)

    def ema(self, old, new, alpha):
        if not math.isfinite(new):
            return old
        if not math.isfinite(old):
            return new
        return (1.0 - alpha) * old + alpha * new

    def slew_limit(self, target, previous, max_rate, dt):
        if dt <= 0.0:
            return target
        dmax = max_rate * dt
        return previous + self.sat(target - previous, -dmax, dmax)

    # ------------------------------------------------------------------
    # ROS callbacks and motion-derived quantities
    # ------------------------------------------------------------------
    def pose_callback(self, msg):
        x = msg.pose.position.x
        y = msg.pose.position.y
        q = msg.pose.orientation
        _, _, yaw = tf.transformations.euler_from_quaternion(
            (q.x, q.y, q.z, q.w))
        yaw = self.normalize_angle(yaw)

        # Prefer the message timestamp when valid; otherwise use arrival time.
        if msg.header.stamp is not None and msg.header.stamp.to_sec() > 1e-9:
            stamp_sec = msg.header.stamp.to_sec()
        else:
            stamp_sec = rospy.Time.now().to_sec()

        if self.prev_pose_stamp_sec is not None:
            dt = stamp_sec - self.prev_pose_stamp_sec
            if 0.001 <= dt <= 0.20:
                dx = x - self.prev_pose_x
                dy = y - self.prev_pose_y
                dyaw = self.normalize_angle(yaw - self.prev_pose_yaw)

                vx = dx / dt
                vy = dy / dt
                speed = math.hypot(vx, vy)

                # Project global velocity onto current body-forward/lateral axes.
                c = math.cos(yaw)
                s = math.sin(yaw)
                v_forward = vx * c + vy * s
                v_lateral = -vx * s + vy * c
                yaw_rate = dyaw / dt

                self.mocap_dt = dt
                self.mocap_vx_raw = vx
                self.mocap_vy_raw = vy
                self.mocap_speed_raw = speed
                self.mocap_forward_raw = v_forward
                self.mocap_lateral_raw = v_lateral
                self.mocap_yaw_rate_raw = yaw_rate

                self.mocap_speed_ema = self.ema(
                    self.mocap_speed_ema, speed, self.speed_ema_alpha)
                self.mocap_forward_ema = self.ema(
                    self.mocap_forward_ema, v_forward, self.speed_ema_alpha)
                self.mocap_yaw_rate_ema = self.ema(
                    self.mocap_yaw_rate_ema, yaw_rate,
                    self.yaw_rate_ema_alpha)

        self.prev_pose_x = x
        self.prev_pose_y = y
        self.prev_pose_yaw = yaw
        self.prev_pose_stamp_sec = stamp_sec

        self.current_x = x
        self.current_y = y
        self.current_yaw = yaw
        self.pose_received = True
        self.last_pose_arrival = rospy.Time.now()

    def odom_callback(self, msg):
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        self.odom_speed = math.hypot(vx, vy)
        self.odom_forward_x = vx
        self.odom_yaw_rate = msg.twist.twist.angular.z
        self.odom_received = True

    # ------------------------------------------------------------------
    # Straight-line controller and command publication
    # ------------------------------------------------------------------
    def line_controller(self):
        y_err = self.current_y - self.line_y

        # For heading_ref=180 deg, +y error produces a slightly downward
        # reference heading (>180 deg), and vice versa.
        theta_ref = self.normalize_angle(
            self.heading_ref + self.line_gain * y_err)
        yaw_err_to_ref = self.normalize_angle(theta_ref - self.current_yaw)
        omega = self.heading_gain * yaw_err_to_ref
        omega = self.sat(omega, -self.omega_max, self.omega_max)
        return self.speed_cmd, omega

    def publish_cmd(self, v, omega, dt, apply_slew=True):
        omega = self.sat(omega, -self.omega_max, self.omega_max)
        if apply_slew:
            omega = self.slew_limit(
                omega, self.last_omega_cmd, self.omega_slew_limit, dt)

        cmd = Twist()
        cmd.linear.x = max(0.0, v)
        cmd.angular.z = omega
        self.cmd_pub.publish(cmd)
        self.last_omega_cmd = omega
        return omega

    # ------------------------------------------------------------------
    # Crossing interpolation
    # ------------------------------------------------------------------
    def interpolate_crossing(self, x_line, x0, y0, yaw0, t0,
                             x1, y1, yaw1, t1):
        dx = x1 - x0
        if abs(dx) < 1e-12:
            alpha = 1.0
        else:
            alpha = (x_line - x0) / dx
        alpha = self.sat(alpha, 0.0, 1.0)

        tc = t0 + alpha * (t1 - t0)
        yc = y0 + alpha * (y1 - y0)
        dyaw = self.normalize_angle(yaw1 - yaw0)
        yawc = self.normalize_angle(yaw0 + alpha * dyaw)
        return tc, yc, yawc

    def check_start_crossing(self, now_sec):
        if self.prev_loop_x is None:
            return False
        crossed = self.prev_loop_x > self.start_line_x >= self.current_x
        if not crossed:
            return False

        tc, yc, yawc = self.interpolate_crossing(
            self.start_line_x,
            self.prev_loop_x, self.prev_loop_y, self.prev_loop_yaw,
            self.prev_loop_time_sec,
            self.current_x, self.current_y, self.current_yaw, now_sec)

        self.start_cross_time_sec = tc
        self.start_cross_y = yc
        self.start_cross_yaw = yawc
        self.measure_start_ros = tc
        self.measure_distance_xy = 0.0
        self.measure_prev_x = self.start_line_x
        self.measure_prev_y = yc
        self.measure_samples = []
        self.state = self.STATE_MEASURE

        rospy.loginfo('================ CALIBRATION MEASUREMENT START ================')
        rospy.loginfo('Interpolated crossing: t=%.6f, x=%.3f, y=%.4f, yaw=%.3f deg',
                      tc, self.start_line_x, yc, math.degrees(yawc))
        rospy.loginfo('Command remains constant at %.4f m/s', self.speed_cmd)
        rospy.loginfo('================================================================')
        return True

    def check_end_crossing(self, now_sec):
        if self.prev_loop_x is None:
            return False
        crossed = self.prev_loop_x > self.end_line_x >= self.current_x
        if not crossed:
            return False

        tc, yc, yawc = self.interpolate_crossing(
            self.end_line_x,
            self.prev_loop_x, self.prev_loop_y, self.prev_loop_yaw,
            self.prev_loop_time_sec,
            self.current_x, self.current_y, self.current_yaw, now_sec)

        self.end_cross_time_sec = tc
        self.end_cross_y = yc
        self.end_cross_yaw = yawc
        self.state = self.STATE_DONE
        return True

    # ------------------------------------------------------------------
    # Raw logging and compact in-memory samples
    # ------------------------------------------------------------------
    def write_raw_row(self, now_sec, omega_cmd):
        if self.start_cross_time_sec is None:
            t_measure = -1.0
        else:
            t_measure = now_sec - self.start_cross_time_sec

        lateral_error = self.current_y - self.line_y
        heading_error = self.normalize_angle(
            self.current_yaw - self.heading_ref)

        self.raw_writer.writerow([
            now_sec, self.state, t_measure,
            self.current_x, self.current_y, math.degrees(self.current_yaw),
            self.line_y, lateral_error, math.degrees(heading_error),
            self.speed_cmd, omega_cmd,
            self.odom_speed, self.odom_forward_x, self.odom_yaw_rate,
            self.mocap_dt, self.mocap_vx_raw, self.mocap_vy_raw,
            self.mocap_speed_raw, self.mocap_forward_raw,
            self.mocap_lateral_raw, self.mocap_yaw_rate_raw,
            self.mocap_speed_ema, self.mocap_forward_ema,
            self.mocap_yaw_rate_ema,
            self.measure_distance_xy,
            self.start_line_x, self.end_line_x, self.target_ground_speed
        ])

        self.raw_row_count += 1
        if self.raw_row_count % 25 == 0:
            self.raw_file.flush()

        # Publish useful live traces.
        live = {
            'mocap_speed': self.mocap_speed_ema,
            'mocap_forward': self.mocap_forward_ema,
            'odom_speed': self.odom_speed,
            'cmd_speed': self.speed_cmd,
            'lateral_error': lateral_error,
            'heading_error_deg': math.degrees(heading_error),
        }
        for key, value in live.items():
            if math.isfinite(value):
                self.pubs[key].publish(Float64(value))

        # Measurement summary sample.
        if self.state == self.STATE_MEASURE and t_measure >= 0.0:
            self.measure_samples.append({
                't': t_measure,
                'x': self.current_x,
                'y': self.current_y,
                'yaw': self.current_yaw,
                'mocap_speed_ema': self.mocap_speed_ema,
                'mocap_forward_ema': self.mocap_forward_ema,
                'odom_speed': self.odom_speed,
                'lateral_error': lateral_error,
                'heading_error': heading_error,
                'cmd_omega': omega_cmd,
            })

    def update_measure_distance(self):
        if self.state != self.STATE_MEASURE:
            return
        if self.measure_prev_x is None:
            self.measure_prev_x = self.current_x
            self.measure_prev_y = self.current_y
            return

        ds = math.hypot(self.current_x - self.measure_prev_x,
                        self.current_y - self.measure_prev_y)
        # Reject impossible mocap jumps from the accumulated distance only.
        if ds <= 0.08:
            self.measure_distance_xy += ds
        self.measure_prev_x = self.current_x
        self.measure_prev_y = self.current_y

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    @staticmethod
    def finite_values(samples, key):
        out = []
        for s in samples:
            v = s[key]
            if math.isfinite(v):
                out.append(v)
        return out

    @staticmethod
    def mean(vals):
        return sum(vals) / len(vals) if vals else float('nan')

    @staticmethod
    def rms(vals):
        return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else float('nan')

    @staticmethod
    def std(vals):
        if len(vals) < 2:
            return float('nan')
        m = sum(vals) / len(vals)
        return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))

    @staticmethod
    def linear_fit(tvals, yvals):
        """Return slope, intercept, R^2 for y ~= intercept + slope*t."""
        if len(tvals) != len(yvals) or len(tvals) < 3:
            return float('nan'), float('nan'), float('nan')
        mt = sum(tvals) / len(tvals)
        my = sum(yvals) / len(yvals)
        s_tt = sum((t - mt) ** 2 for t in tvals)
        if s_tt <= 1e-14:
            return float('nan'), float('nan'), float('nan')
        s_ty = sum((t - mt) * (y - my) for t, y in zip(tvals, yvals))
        slope = s_ty / s_tt
        intercept = my - slope * mt
        ss_res = sum((y - (intercept + slope * t)) ** 2
                     for t, y in zip(tvals, yvals))
        ss_tot = sum((y - my) ** 2 for y in yvals)
        if ss_tot <= 1e-14:
            r2 = 1.0 if ss_res <= 1e-14 else float('nan')
        else:
            r2 = 1.0 - ss_res / ss_tot
        return slope, intercept, r2

    def write_summary(self):
        if self.summary_written:
            return
        if self.start_cross_time_sec is None or self.end_cross_time_sec is None:
            rospy.logwarn('Calibration summary not written: run did not cross both lines.')
            return

        duration = self.end_cross_time_sec - self.start_cross_time_sec
        if duration <= 0.0:
            rospy.logerr('Invalid calibration duration %.6f s', duration)
            return

        line_distance = abs(self.start_line_x - self.end_line_x)
        v_line_x = line_distance / duration

        # Keep only steady interior samples for speed statistics.
        t_end_local = duration
        trim = min(self.trim_time, 0.20 * duration)
        trimmed = [
            s for s in self.measure_samples
            if s['t'] >= trim and s['t'] <= (t_end_local - trim)
        ]
        if len(trimmed) < 10:
            trimmed = list(self.measure_samples)

        mocap_speed = self.finite_values(trimmed, 'mocap_speed_ema')
        mocap_forward = self.finite_values(trimmed, 'mocap_forward_ema')
        odom_speed = self.finite_values(trimmed, 'odom_speed')
        lateral = self.finite_values(trimmed, 'lateral_error')
        heading_deg = [math.degrees(v) for v in
                       self.finite_values(trimmed, 'heading_error')]
        cmd_omega = self.finite_values(trimmed, 'cmd_omega')

        mean_mocap_speed = self.mean(mocap_speed)
        std_mocap_speed = self.std(mocap_speed)
        mean_mocap_forward = self.mean(mocap_forward)
        mean_odom_speed = self.mean(odom_speed)
        rms_lat = self.rms(lateral)
        max_lat = max([abs(v) for v in lateral]) if lateral else float('nan')
        rms_heading_deg = self.rms(heading_deg)
        max_heading_deg = max([abs(v) for v in heading_deg]) if heading_deg else float('nan')
        max_cmd_omega = max([abs(v) for v in cmd_omega]) if cmd_omega else float('nan')

        path_speed = self.measure_distance_xy / duration

        # Robust NOKOV position-vs-time fit.  Use progress along the x
        # measurement direction so that the fitted speed is positive for both
        # increasing-x and decreasing-x experiments.
        t_fit = [smp['t'] for smp in trimmed]
        line_sign = 1.0 if self.end_line_x > self.start_line_x else -1.0
        progress_fit = [line_sign * (smp['x'] - self.start_line_x)
                        for smp in trimmed]
        fit_slope, fit_intercept, fit_r2 = self.linear_fit(t_fit, progress_fit)
        v_fit_x = fit_slope if math.isfinite(fit_slope) else float('nan')

        # PRIMARY feedforward correction: interpolated line-crossing speed.
        # This is deliberately independent of the asynchronous NOKOV
        # finite-difference velocity estimate.
        if math.isfinite(v_line_x) and v_line_x > 1e-4:
            ff_scale_line = self.target_ground_speed / v_line_x
            corrected_cmd_line = self.speed_cmd * ff_scale_line
        else:
            ff_scale_line = float('nan')
            corrected_cmd_line = float('nan')

        # Independent correction estimate from the linear position fit.
        if math.isfinite(v_fit_x) and v_fit_x > 1e-4:
            ff_scale_fit = self.target_ground_speed / v_fit_x
            corrected_cmd_fit = self.speed_cmd * ff_scale_fit
        else:
            ff_scale_fit = float('nan')
            corrected_cmd_fit = float('nan')

        # Recommended value is line-crossing based.
        ff_scale = ff_scale_line
        corrected_cmd = corrected_cmd_line

        # Compare odometry against the robust line-based ground speed.
        odom_bias_line = (mean_odom_speed - v_line_x
                          if math.isfinite(mean_odom_speed) else float('nan'))
        odom_ratio_line = (mean_odom_speed / v_line_x
                           if math.isfinite(mean_odom_speed) and v_line_x > 1e-4
                           else float('nan'))

        # Keep these derivative-based comparisons for diagnostics only.
        odom_bias_mocap_diag = (mean_odom_speed - mean_mocap_speed
                                if math.isfinite(mean_odom_speed) and
                                math.isfinite(mean_mocap_speed) else float('nan'))

        fields = [
            'speed_cmd', 'target_ground_speed',
            'start_line_x', 'end_line_x', 'line_distance',
            'start_cross_time_ros', 'end_cross_time_ros', 'duration',
            'start_cross_y', 'end_cross_y',
            'start_cross_yaw_deg', 'end_cross_yaw_deg',
            'v_line_x', 'path_length_xy', 'v_path_xy',
            'v_fit_x', 'fit_r2',
            'trim_time', 'n_samples_total', 'n_samples_trim',
            'mean_mocap_speed_trim_DIAGNOSTIC', 'std_mocap_speed_trim_DIAGNOSTIC',
            'mean_mocap_forward_trim_DIAGNOSTIC', 'mean_odom_speed_trim',
            'odom_minus_line', 'odom_over_line',
            'odom_minus_mocap_DIAGNOSTIC',
            'rms_lateral_error', 'max_abs_lateral_error',
            'rms_heading_error_deg', 'max_abs_heading_error_deg',
            'max_abs_cmd_omega',
            'speed_error_line', 'speed_error_fit',
            'feedforward_scale_line', 'corrected_cmd_line',
            'feedforward_scale_fit', 'corrected_cmd_fit',
            'feedforward_scale_for_target', 'suggested_corrected_cmd'
        ]

        row = {
            'speed_cmd': self.speed_cmd,
            'target_ground_speed': self.target_ground_speed,
            'start_line_x': self.start_line_x,
            'end_line_x': self.end_line_x,
            'line_distance': line_distance,
            'start_cross_time_ros': self.start_cross_time_sec,
            'end_cross_time_ros': self.end_cross_time_sec,
            'duration': duration,
            'start_cross_y': self.start_cross_y,
            'end_cross_y': self.end_cross_y,
            'start_cross_yaw_deg': math.degrees(self.start_cross_yaw),
            'end_cross_yaw_deg': math.degrees(self.end_cross_yaw),
            'v_line_x': v_line_x,
            'path_length_xy': self.measure_distance_xy,
            'v_path_xy': path_speed,
            'v_fit_x': v_fit_x,
            'fit_r2': fit_r2,
            'trim_time': trim,
            'n_samples_total': len(self.measure_samples),
            'n_samples_trim': len(trimmed),
            'mean_mocap_speed_trim_DIAGNOSTIC': mean_mocap_speed,
            'std_mocap_speed_trim_DIAGNOSTIC': std_mocap_speed,
            'mean_mocap_forward_trim_DIAGNOSTIC': mean_mocap_forward,
            'mean_odom_speed_trim': mean_odom_speed,
            'odom_minus_line': odom_bias_line,
            'odom_over_line': odom_ratio_line,
            'odom_minus_mocap_DIAGNOSTIC': odom_bias_mocap_diag,
            'rms_lateral_error': rms_lat,
            'max_abs_lateral_error': max_lat,
            'rms_heading_error_deg': rms_heading_deg,
            'max_abs_heading_error_deg': max_heading_deg,
            'max_abs_cmd_omega': max_cmd_omega,
            'speed_error_line': v_line_x - self.target_ground_speed,
            'speed_error_fit': v_fit_x - self.target_ground_speed,
            'feedforward_scale_line': ff_scale_line,
            'corrected_cmd_line': corrected_cmd_line,
            'feedforward_scale_fit': ff_scale_fit,
            'corrected_cmd_fit': corrected_cmd_fit,
            'feedforward_scale_for_target': ff_scale,
            'suggested_corrected_cmd': corrected_cmd,
        }

        with open(self.summary_csv_path, 'w') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerow(row)

        self.summary_written = True

        rospy.loginfo('================ SPEED CALIBRATION SUMMARY ================')
        rospy.loginfo('command speed                  = %.5f m/s', self.speed_cmd)
        rospy.loginfo('measurement duration           = %.5f s', duration)
        rospy.loginfo('line-based avg speed [PRIMARY] = %.5f m/s', v_line_x)
        rospy.loginfo('position-fit speed  [CHECK]    = %.5f m/s (R^2=%.7f)',
                      v_fit_x, fit_r2)
        rospy.loginfo('path-length avg speed [CHECK]  = %.5f m/s', path_speed)
        rospy.loginfo('odom mean speed                 = %.5f m/s', mean_odom_speed)
        rospy.loginfo('odom - line speed               = %+.5f m/s', odom_bias_line)
        rospy.loginfo('odom / line speed               = %.6f', odom_ratio_line)
        rospy.logwarn('instantaneous NOKOV derivative = %.5f +/- %.5f m/s [DIAGNOSTIC ONLY]',
                      mean_mocap_speed, std_mocap_speed)
        rospy.loginfo('lateral RMS / max               = %.4f / %.4f m', rms_lat, max_lat)
        rospy.loginfo('heading RMS / max               = %.3f / %.3f deg',
                      rms_heading_deg, max_heading_deg)
        rospy.loginfo('line-based speed error          = %+.5f m/s (%+.3f%%)',
                      v_line_x - self.target_ground_speed,
                      100.0 * (v_line_x / self.target_ground_speed - 1.0))
        rospy.loginfo('FF scale from line crossing     = %.6f', ff_scale_line)
        rospy.loginfo('corrected cmd from line         = %.5f m/s', corrected_cmd_line)
        rospy.loginfo('FF scale from position fit      = %.6f', ff_scale_fit)
        rospy.loginfo('corrected cmd from fit          = %.5f m/s', corrected_cmd_fit)
        rospy.loginfo('RECOMMENDED next cmd            = %.5f m/s', corrected_cmd)
        rospy.loginfo('raw CSV                         = %s', self.raw_csv_path)
        rospy.loginfo('summary CSV                     = %s', self.summary_csv_path)
        rospy.loginfo('===========================================================')

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    def shutdown_hook(self):
        try:
            self.publish_cmd(0.0, 0.0, 0.02, apply_slew=False)
        except Exception:
            pass

        try:
            if self.end_cross_time_sec is not None and not self.summary_written:
                self.write_summary()
        except Exception as exc:
            rospy.logerr('Could not write calibration summary on shutdown: %s', str(exc))

        if hasattr(self, 'raw_file') and not self.raw_file.closed:
            self.raw_file.flush()
            self.raw_file.close()
            rospy.loginfo('Raw calibration CSV saved to: %s', self.raw_csv_path)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        rospy.loginfo('Waiting for NOKOV pose...')
        try:
            msg = rospy.wait_for_message('/vrpn_client_node/car1/pose',
                                         PoseStamped, timeout=8.0)
            self.pose_callback(msg)
        except rospy.ROSException:
            rospy.logerr('No NOKOV pose received. Node exits.')
            return

        if self.current_x <= self.start_line_x:
            rospy.logerr('Initial x=%.3f must be > start line x=%.3f. '
                         'Place car near x~=2 and restart.',
                         self.current_x, self.start_line_x)
            return

        rospy.loginfo('Approach started. Measurement has NOT started yet.')

        while not rospy.is_shutdown():
            now = rospy.Time.now()
            now_sec = now.to_sec()

            if self.last_loop_time is None:
                dt = 0.02
            else:
                dt = (now - self.last_loop_time).to_sec()
                if dt <= 0.001 or dt > 0.20:
                    dt = 0.02
            self.last_loop_time = now

            # Mocap watchdog.
            if (self.last_pose_arrival is None or
                    (now - self.last_pose_arrival).to_sec() > self.mocap_timeout):
                rospy.logerr_throttle(0.5, 'NOKOV pose stale; stopping vehicle.')
                self.publish_cmd(0.0, 0.0, dt, apply_slew=False)
                self.state = self.STATE_ABORT

            if self.state in (self.STATE_APPROACH, self.STATE_MEASURE):
                lateral_error = self.current_y - self.line_y
                heading_error = self.normalize_angle(
                    self.current_yaw - self.heading_ref)

                if abs(lateral_error) > self.max_abs_lateral_error:
                    rospy.logerr('Calibration aborted: lateral error %.3f m exceeds %.3f m.',
                                 lateral_error, self.max_abs_lateral_error)
                    self.state = self.STATE_ABORT
                    continue
                if abs(heading_error) > self.max_abs_heading_error:
                    rospy.logerr('Calibration aborted: heading error %.2f deg exceeds %.2f deg.',
                                 math.degrees(heading_error),
                                 math.degrees(self.max_abs_heading_error))
                    self.state = self.STATE_ABORT
                    continue

                v_cmd, omega_raw = self.line_controller()
                omega_cmd = self.publish_cmd(v_cmd, omega_raw, dt)

                # Accumulate actual path length only after start crossing.
                self.update_measure_distance()

                # Log before state transitions so every sample is retained.
                self.write_raw_row(now_sec, omega_cmd)

                # Check start and end crossings using consecutive loop samples.
                if self.state == self.STATE_APPROACH:
                    if self.check_start_crossing(now_sec):
                        # Reset distance anchor to interpolated crossing.
                        self.measure_prev_x = self.start_line_x
                        self.measure_prev_y = self.start_cross_y

                elif self.state == self.STATE_MEASURE:
                    t_measure = now_sec - self.start_cross_time_sec
                    if self.check_end_crossing(now_sec):
                        self.publish_cmd(0.0, 0.0, dt, apply_slew=False)
                        self.write_summary()
                        rospy.loginfo('Calibration run complete; vehicle stopped.')
                    elif t_measure > self.measurement_timeout:
                        rospy.logerr('Calibration timeout after %.2f s without end-line crossing.',
                                     t_measure)
                        self.state = self.STATE_ABORT

            elif self.state == self.STATE_DONE:
                self.publish_cmd(0.0, 0.0, dt, apply_slew=False)
                self.write_raw_row(now_sec, 0.0)
                rospy.sleep(0.3)
                return

            elif self.state == self.STATE_ABORT:
                self.publish_cmd(0.0, 0.0, dt, apply_slew=False)
                self.write_raw_row(now_sec, 0.0)
                rospy.logerr('Calibration aborted. Raw CSV retained: %s',
                             self.raw_csv_path)
                return

            # Update loop sample for next crossing interpolation.
            self.prev_loop_x = self.current_x
            self.prev_loop_y = self.current_y
            self.prev_loop_yaw = self.current_yaw
            self.prev_loop_time_sec = now_sec

            self.rate.sleep()


if __name__ == '__main__':
    try:
        node = NanoCarSpeedCalibration()
        node.run()
    except rospy.ROSInterruptException:
        pass

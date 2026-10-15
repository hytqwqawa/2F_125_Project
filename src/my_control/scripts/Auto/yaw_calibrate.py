#!/usr/bin/env python3
# coding: utf-8

import csv
import json
import math
import os
from datetime import datetime

import numpy as np
import rospy
import tf
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry


class YawRateCurvatureCalibrationV2:
    """
    One-shot yaw-rate / curvature calibration, V2.

    Main change from V1
    -------------------
    V1 alternated command sign every plateau, so a large part of each fitting
    window contained reversal transients. V2 uses two monotone staircases:

        0 -> -0.05 -> -0.10 -> -0.15 -> -0.20 -> -0.24
        -> zero reset ->
        0 -> +0.05 -> +0.10 -> +0.15 -> +0.20 -> +0.24  [rad/s]

    Each nonzero plateau is split into:
      1) settling phase, with automatic stability detection from odometry yaw rate;
      2) a dedicated measurement window;
      3) NOKOV yaw-vs-time linear regression only on the measurement window.

    This keeps the whole calibration in one physical run while greatly reducing
    sign-history / overshoot contamination of the static map.
    """

    def __init__(self):
        rospy.init_node('yaw_rate_curvature_calibration_v2', anonymous=False)

        # ---------------- ROS interfaces ----------------
        self.pose_topic = rospy.get_param('~pose_topic', '/vrpn_client_node/car1/pose')
        self.odom_topic = rospy.get_param('~odom_topic', '/car1/odom')
        self.cmd_topic = rospy.get_param('~cmd_topic', '/car1/cmd_vel')

        self.cmd_pub = rospy.Publisher(self.cmd_topic, Twist, queue_size=10)
        rospy.Subscriber(self.pose_topic, PoseStamped, self.pose_callback, queue_size=50)
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=50)

        # ---------------- physical condition ----------------
        self.v_ref = 0.400
        self.v_cmd = float(rospy.get_param('~linear_cmd', 0.414))

        # Approach: same forward speed as A1. Calibration starts at decreasing-x
        # crossing of start_x, then yaw command is first set to zero for pre-settle.
        self.start_x = float(rospy.get_param('~start_x', 1.50))
        self.approach_y = float(rospy.get_param('~approach_y', 0.00))
        self.approach_yaw = math.radians(float(rospy.get_param('~approach_yaw_deg', 180.0)))
        self.approach_k_y = float(rospy.get_param('~approach_k_y', 0.80))
        self.approach_k_yaw = float(rospy.get_param('~approach_k_yaw', 1.20))
        self.approach_omega_max = float(rospy.get_param('~approach_omega_max', 0.20))

        # ---------------- one-shot monotone staircases ----------------
        default_levels = [0.05, 0.10, 0.15, 0.20, 0.24]
        levels = rospy.get_param('~omega_levels', default_levels)
        self.levels = sorted(set(abs(float(x)) for x in levels if abs(float(x)) > 1e-6))
        if len(self.levels) < 3:
            raise ValueError('Need at least three positive omega levels')

        self.neg_sequence = [-x for x in self.levels]
        self.pos_sequence = [+x for x in self.levels]

        # Initial zero-yaw-rate washout after the start-line crossing.
        self.prezero_min = float(rospy.get_param('~prezero_min', 0.60))
        self.prezero_max = float(rospy.get_param('~prezero_max', 1.20))

        # Zero reset between negative and positive staircases.
        self.zero_reset_min = float(rospy.get_param('~zero_reset_min', 0.65))
        self.zero_reset_max = float(rospy.get_param('~zero_reset_max', 1.20))

        # Per plateau: automatic stability detection, then a clean measurement window.
        self.min_settle = float(rospy.get_param('~min_settle', 0.45))
        self.max_settle = float(rospy.get_param('~max_settle', 0.80))
        self.measure_duration = float(rospy.get_param('~measure_duration', 0.45))
        self.stability_window = float(rospy.get_param('~stability_window', 0.25))
        self.stability_std_max = float(rospy.get_param('~stability_std_max', 0.018))
        self.stability_slope_max = float(rospy.get_param('~stability_slope_max', 0.10))
        self.zero_mean_max = float(rospy.get_param('~zero_mean_max', 0.030))

        # ---------------- safety ----------------
        self.x_min = float(rospy.get_param('~x_min', -3.20))
        self.x_max = float(rospy.get_param('~x_max', +3.20))
        self.y_min = float(rospy.get_param('~y_min', -1.70))
        self.y_max = float(rospy.get_param('~y_max', +1.70))
        self.pose_watchdog = float(rospy.get_param('~pose_watchdog', 0.10))
        self.max_total_time = float(rospy.get_param('~max_total_time', 18.0))

        # Desired actual yaw rates for inverse table: |u| = 0.1 ... 0.5 1/m at 0.4 m/s.
        self.desired_actual_omega = [0.04, 0.08, 0.12, 0.16, 0.20]

        # ---------------- live state ----------------
        self.pose_received = False
        self.pose_seq = 0
        self.last_processed_pose_seq = -1
        self.pose_stamp = None
        self.pose_stamp_source = 'none'
        self.pose_dt = float('nan')
        self.last_pose_receipt_wall = None

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.yaw_unwrapped = 0.0
        self._yaw_unwrap_initialized = False
        self._last_yaw_wrapped = 0.0

        self.odom_speed = float('nan')
        self.odom_yaw_rate = float('nan')

        self.state = 'WAIT_POSE'
        self.crossing_stamp = None
        self.cal_start_stamp = None
        self.state_start_stamp = None
        self.prev_fresh_pose = None

        self.side = None           # 'NEG' or 'POS'
        self.side_index = -1
        self.global_segment_index = -1
        self.current_cmd_omega = 0.0
        self.previous_cmd_omega = 0.0
        self.segment_start_stamp = None
        self.measure_start_stamp = None
        self.measurement_started = False
        self.measurement_reason = ''
        self.segment_samples = []
        self.segment_results = []

        self.completed = False
        self.aborted = False
        self.abort_reason = ''

        self.last_cmd_v = 0.0
        self.last_cmd_omega = 0.0

        # ---------------- logging ----------------
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        home = os.path.expanduser('~')
        self.raw_path = os.path.join(home, 'yaw_cal_v2_raw_{}.csv'.format(stamp))
        self.segment_path = os.path.join(home, 'yaw_cal_v2_segments_{}.csv'.format(stamp))
        self.inverse_path = os.path.join(home, 'yaw_cal_v2_inverse_{}.csv'.format(stamp))
        self.json_path = os.path.join(home, 'yaw_cal_v2_{}.json'.format(stamp))

        self.raw_file = open(self.raw_path, 'w')
        self.raw_writer = csv.writer(self.raw_file)
        self.raw_writer.writerow([
            'wall_time', 'pose_stamp', 'pose_stamp_source', 'pose_seq', 'pose_dt',
            'state', 'side', 'segment_index', 'side_index',
            'segment_elapsed', 'measuring', 'measurement_reason',
            'linear_cmd', 'omega_cmd', 'previous_omega_cmd',
            'x', 'y', 'yaw_deg', 'yaw_unwrapped_deg',
            'odom_speed', 'odom_yaw_rate',
            'stability_n', 'stability_mean', 'stability_std', 'stability_slope',
            'arena_safe'
        ])
        self.raw_rows_since_flush = 0
        rospy.on_shutdown(self.shutdown_hook)

        rospy.loginfo('===========================================================')
        rospy.loginfo('One-shot yaw-rate / curvature calibration V2 initialized')
        rospy.loginfo('Place car near (2.0, %.2f) m, yaw about 180 deg.', self.approach_y)
        rospy.loginfo('Calibration begins at decreasing-x crossing x=%.2f m.', self.start_x)
        rospy.loginfo('V_ref=%.3f m/s | actuator linear cmd=%.3f m/s', self.v_ref, self.v_cmd)
        rospy.loginfo('Negative staircase: %s', ', '.join('{:+.2f}'.format(v) for v in self.neg_sequence))
        rospy.loginfo('Then zero reset, then positive staircase: %s',
                      ', '.join('{:+.2f}'.format(v) for v in self.pos_sequence))
        rospy.loginfo('Plateau logic: min settle %.2f s, max settle %.2f s, measure %.2f s',
                      self.min_settle, self.max_settle, self.measure_duration)
        rospy.loginfo('Stability test: %.2f s window, odom std <= %.3f rad/s, |slope| <= %.3f rad/s^2',
                      self.stability_window, self.stability_std_max, self.stability_slope_max)
        rospy.loginfo('NOKOV yaw regression is performed ONLY on the dedicated measurement window.')
        rospy.loginfo('Raw CSV: %s', self.raw_path)
        rospy.loginfo('===========================================================')

    @staticmethod
    def normalize_angle(a):
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def clamp(x, lo, hi):
        return max(lo, min(hi, x))

    def message_stamp(self, msg):
        if msg.header.stamp and msg.header.stamp.to_sec() > 1.0:
            return msg.header.stamp.to_sec(), 'header'
        return rospy.Time.now().to_sec(), 'receipt'

    def pose_callback(self, msg):
        stamp, source = self.message_stamp(msg)
        q = msg.pose.orientation
        _, _, yaw = tf.transformations.euler_from_quaternion((q.x, q.y, q.z, q.w))

        if not self._yaw_unwrap_initialized:
            self.yaw_unwrapped = yaw
            self._last_yaw_wrapped = yaw
            self._yaw_unwrap_initialized = True
        else:
            dyaw = self.normalize_angle(yaw - self._last_yaw_wrapped)
            self.yaw_unwrapped += dyaw
            self._last_yaw_wrapped = yaw

        if self.pose_stamp is not None:
            dt = stamp - self.pose_stamp
            self.pose_dt = dt if dt > 0.0 else float('nan')

        self.x = msg.pose.position.x
        self.y = msg.pose.position.y
        self.yaw = yaw
        self.pose_stamp = stamp
        self.pose_stamp_source = source
        self.pose_seq += 1
        self.pose_received = True
        self.last_pose_receipt_wall = rospy.Time.now().to_sec()

    def odom_callback(self, msg):
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        self.odom_speed = math.hypot(vx, vy)
        self.odom_yaw_rate = msg.twist.twist.angular.z

    def publish_cmd(self, v, omega):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(omega)
        self.last_cmd_v = cmd.linear.x
        self.last_cmd_omega = cmd.angular.z
        self.cmd_pub.publish(cmd)

    def stop_vehicle(self):
        for _ in range(5):
            self.publish_cmd(0.0, 0.0)
            rospy.sleep(0.02)

    def arena_safe(self):
        return (self.x_min <= self.x <= self.x_max and
                self.y_min <= self.y <= self.y_max)

    def approach_command(self):
        e_y = self.y - self.approach_y
        e_yaw = self.normalize_angle(self.approach_yaw - self.yaw)
        omega = self.approach_k_yaw * e_yaw - self.approach_k_y * e_y
        omega = self.clamp(omega, -self.approach_omega_max, self.approach_omega_max)
        return self.v_cmd, omega

    def make_sample(self, segment_elapsed=0.0):
        return {
            'stamp': self.pose_stamp,
            'segment_elapsed': float(segment_elapsed),
            'x': self.x,
            'y': self.y,
            'yaw': self.yaw,
            'yaw_unwrapped': self.yaw_unwrapped,
            'odom_speed': self.odom_speed,
            'odom_yaw_rate': self.odom_yaw_rate,
        }

    def stability_metrics(self, samples, now_stamp):
        recent = [s for s in samples
                  if now_stamp - s['stamp'] <= self.stability_window
                  and np.isfinite(s['odom_yaw_rate'])]
        if len(recent) < 8:
            return {'n': len(recent), 'mean': float('nan'), 'std': float('nan'),
                    'slope': float('nan'), 'stable': False}

        t_abs = np.array([s['stamp'] for s in recent], dtype=float)
        t = t_abs - t_abs[0]
        w = np.array([s['odom_yaw_rate'] for s in recent], dtype=float)
        mean = float(np.mean(w))
        std = float(np.std(w))
        if t[-1] > 1e-6:
            A = np.column_stack((t, np.ones_like(t)))
            coeff, _, _, _ = np.linalg.lstsq(A, w, rcond=None)
            slope = float(coeff[0])
        else:
            slope = float('inf')
        stable = (std <= self.stability_std_max and
                  abs(slope) <= self.stability_slope_max)
        return {'n': len(recent), 'mean': mean, 'std': std,
                'slope': slope, 'stable': bool(stable)}

    def zero_stable(self, samples, now_stamp):
        m = self.stability_metrics(samples, now_stamp)
        m['stable'] = bool(m['stable'] and np.isfinite(m['mean']) and
                           abs(m['mean']) <= self.zero_mean_max)
        return m

    def start_after_crossing(self, crossing_stamp):
        self.crossing_stamp = crossing_stamp
        self.cal_start_stamp = crossing_stamp
        self.state = 'PREZERO'
        self.state_start_stamp = crossing_stamp
        self.segment_samples = []
        self.previous_cmd_omega = self.last_cmd_omega
        self.current_cmd_omega = 0.0
        rospy.loginfo('================ CALIBRATION V2 START =====================')
        rospy.loginfo('Start crossing timestamp = %.6f', crossing_stamp)
        rospy.loginfo('Start pose approximately x=%.3f, y=%.3f, yaw=%.3f deg',
                      self.x, self.y, math.degrees(self.yaw))
        rospy.loginfo('PREZERO: omega_cmd=0 until yaw-rate settles (%.2f...%.2f s).',
                      self.prezero_min, self.prezero_max)
        rospy.loginfo('===========================================================')

    def start_plateau(self, side, side_index, cmd_omega, now_stamp):
        self.state = 'PLATEAU'
        self.side = side
        self.side_index = side_index
        self.global_segment_index += 1
        self.previous_cmd_omega = self.current_cmd_omega
        self.current_cmd_omega = float(cmd_omega)
        self.segment_start_stamp = now_stamp
        self.measure_start_stamp = None
        self.measurement_started = False
        self.measurement_reason = ''
        self.segment_samples = []
        rospy.loginfo('SEG %02d | %s %d/%d | cmd omega=%+.3f rad/s | previous=%+.3f',
                      self.global_segment_index + 1, side, side_index + 1,
                      len(self.levels), self.current_cmd_omega, self.previous_cmd_omega)

    def start_zero_reset(self, now_stamp):
        self.state = 'ZERO_RESET'
        self.state_start_stamp = now_stamp
        self.previous_cmd_omega = self.current_cmd_omega
        self.current_cmd_omega = 0.0
        self.segment_samples = []
        rospy.loginfo('---------------- ZERO RESET -------------------------------')
        rospy.loginfo('Negative staircase completed. omega_cmd=0 until settled, then positive staircase.')

    def begin_measurement(self, reason):
        self.measurement_started = True
        self.measure_start_stamp = self.pose_stamp
        self.measurement_reason = reason
        rospy.loginfo('  measurement START at settle t=%.3f s [%s]',
                      self.pose_stamp - self.segment_start_stamp, reason)

    def analyze_segment(self, idx, side, side_idx, cmd_omega, previous_cmd, samples,
                        measure_start_stamp, measurement_reason):
        valid = [s for s in samples if s['stamp'] >= measure_start_stamp - 1e-9]
        if len(valid) < 8:
            raise RuntimeError('Too few measurement samples in segment {}'.format(idx))

        t_abs = np.array([s['stamp'] for s in valid], dtype=float)
        t = t_abs - t_abs[0]
        yaw = np.array([s['yaw_unwrapped'] for s in valid], dtype=float)
        x = np.array([s['x'] for s in valid], dtype=float)
        y = np.array([s['y'] for s in valid], dtype=float)
        odom_omega = np.array([s['odom_yaw_rate'] for s in valid], dtype=float)
        odom_speed = np.array([s['odom_speed'] for s in valid], dtype=float)

        A = np.column_stack((t, np.ones_like(t)))
        coeff, _, _, _ = np.linalg.lstsq(A, yaw, rcond=None)
        slope = float(coeff[0])
        yaw_hat = A.dot(coeff)
        ss_res = float(np.sum((yaw - yaw_hat) ** 2))
        ss_tot = float(np.sum((yaw - np.mean(yaw)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-14 else 1.0

        dx = np.diff(x)
        dy = np.diff(y)
        path_length = float(np.sum(np.hypot(dx, dy)))
        duration = float(t[-1] - t[0])
        path_speed = path_length / duration if duration > 1e-9 else float('nan')

        yaw_delta = float(yaw[-1] - yaw[0])
        curvature_delta = yaw_delta / path_length if path_length > 1e-9 else float('nan')
        curvature_fit = slope / path_speed if path_speed > 1e-9 else float('nan')
        gain_ratio = slope / cmd_omega if abs(cmd_omega) > 1e-9 else float('nan')

        settle_time = float(measure_start_stamp - self.segment_start_stamp)
        odom_mean = float(np.nanmean(odom_omega))
        odom_std = float(np.nanstd(odom_omega))

        return {
            'segment_index': int(idx),
            'side': side,
            'side_index': int(side_idx),
            'previous_cmd_omega': float(previous_cmd),
            'cmd_omega': float(cmd_omega),
            'delta_cmd_omega': float(cmd_omega - previous_cmd),
            'magnitude': abs(float(cmd_omega)),
            'measurement_reason': measurement_reason,
            'settle_time': settle_time,
            'n_samples': len(valid),
            'fit_duration': duration,
            'omega_actual_fit': slope,
            'yaw_fit_r2': r2,
            'path_length': path_length,
            'path_speed': path_speed,
            'curvature_fit': curvature_fit,
            'curvature_delta': curvature_delta,
            'gain_ratio': gain_ratio,
            'odom_yaw_rate_mean': odom_mean,
            'odom_yaw_rate_std': odom_std,
            'odom_speed_mean': float(np.nanmean(odom_speed)),
            'yaw_delta_deg': math.degrees(yaw_delta),
        }

    def finish_current_plateau(self, now_stamp):
        try:
            result = self.analyze_segment(
                self.global_segment_index, self.side, self.side_index,
                self.current_cmd_omega, self.previous_cmd_omega,
                self.segment_samples, self.measure_start_stamp,
                self.measurement_reason)
        except Exception as exc:
            self.abort('Segment analysis failed: {}'.format(exc))
            return

        self.segment_results.append(result)
        rospy.loginfo(
            'SEG %02d DONE cmd=%+.3f -> actual=%+.5f rad/s | gain=%.4f | R2=%.6f | '
            'settle=%.3f s | v_path=%.4f | u_actual=%+.4f 1/m | odom_std=%.4f',
            result['segment_index'] + 1, result['cmd_omega'],
            result['omega_actual_fit'], result['gain_ratio'], result['yaw_fit_r2'],
            result['settle_time'], result['path_speed'], result['curvature_fit'],
            result['odom_yaw_rate_std'])

        if self.side == 'NEG':
            next_idx = self.side_index + 1
            if next_idx < len(self.neg_sequence):
                self.start_plateau('NEG', next_idx, self.neg_sequence[next_idx], now_stamp)
            else:
                self.start_zero_reset(now_stamp)
        elif self.side == 'POS':
            next_idx = self.side_index + 1
            if next_idx < len(self.pos_sequence):
                self.start_plateau('POS', next_idx, self.pos_sequence[next_idx], now_stamp)
            else:
                self.complete_calibration()

    @staticmethod
    def fit_affine(cmd, actual):
        cmd = np.asarray(cmd, dtype=float)
        actual = np.asarray(actual, dtype=float)
        A = np.column_stack((cmd, np.ones_like(cmd)))
        coeff, _, _, _ = np.linalg.lstsq(A, actual, rcond=None)
        g = float(coeff[0])
        b = float(coeff[1])
        pred = A.dot(coeff)
        ss_res = float(np.sum((actual - pred) ** 2))
        ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-14 else 1.0
        denom = float(np.dot(cmd, cmd))
        g0 = float(np.dot(cmd, actual) / denom) if denom > 1e-14 else float('nan')
        return g, b, r2, g0

    @staticmethod
    def inverse_interp(desired_mag, measured_actual_mag, measured_cmd_mag):
        pairs = sorted((float(a), float(c)) for a, c in zip(measured_actual_mag, measured_cmd_mag)
                       if np.isfinite(a) and np.isfinite(c) and a > 1e-6)
        xx = []
        yy = []
        for a, c in pairs:
            if len(xx) == 0 or a > xx[-1] + 1e-5:
                xx.append(a)
                yy.append(c)
        if len(xx) < 2:
            return float('nan')
        if desired_mag <= xx[0]:
            return yy[0] * desired_mag / max(xx[0], 1e-9)
        if desired_mag >= xx[-1]:
            slope = (yy[-1] - yy[-2]) / max(xx[-1] - xx[-2], 1e-9)
            return yy[-1] + slope * (desired_mag - xx[-1])
        return float(np.interp(desired_mag, xx, yy))

    def write_segment_csv(self):
        header = [
            'segment_index', 'side', 'side_index',
            'previous_cmd_omega', 'cmd_omega', 'delta_cmd_omega', 'magnitude',
            'measurement_reason', 'settle_time', 'n_samples', 'fit_duration',
            'omega_actual_fit', 'yaw_fit_r2', 'path_length', 'path_speed',
            'curvature_fit', 'curvature_delta', 'gain_ratio',
            'odom_yaw_rate_mean', 'odom_yaw_rate_std', 'odom_speed_mean', 'yaw_delta_deg'
        ]
        with open(self.segment_path, 'w') as f:
            w = csv.writer(f)
            w.writerow(header)
            for r in self.segment_results:
                w.writerow([r[k] for k in header])

    def complete_calibration(self):
        if self.completed:
            return
        self.completed = True
        self.state = 'DONE'
        self.stop_vehicle()
        self.write_segment_csv()

        neg = [r for r in self.segment_results if r['side'] == 'NEG']
        pos = [r for r in self.segment_results if r['side'] == 'POS']
        if len(neg) < 3 or len(pos) < 3:
            rospy.logerr('Not enough valid segments for final calibration fit.')
            return

        neg_cmd = [r['cmd_omega'] for r in neg]
        neg_actual = [r['omega_actual_fit'] for r in neg]
        pos_cmd = [r['cmd_omega'] for r in pos]
        pos_actual = [r['omega_actual_fit'] for r in pos]

        g_neg, b_neg, r2_neg, g0_neg = self.fit_affine(neg_cmd, neg_actual)
        g_pos, b_pos, r2_pos, g0_pos = self.fit_affine(pos_cmd, pos_actual)

        neg_actual_mag = [abs(v) for v in neg_actual]
        neg_cmd_mag = [abs(v) for v in neg_cmd]
        pos_actual_mag = [abs(v) for v in pos_actual]
        pos_cmd_mag = [abs(v) for v in pos_cmd]

        inverse_rows = []
        for omega_des_mag in self.desired_actual_omega:
            cmd_neg_mag = self.inverse_interp(omega_des_mag, neg_actual_mag, neg_cmd_mag)
            cmd_pos_mag = self.inverse_interp(omega_des_mag, pos_actual_mag, pos_cmd_mag)
            inverse_rows.append({
                'desired_curvature': omega_des_mag / self.v_ref,
                'desired_omega_negative': -omega_des_mag,
                'recommended_cmd_negative': -cmd_neg_mag,
                'desired_omega_positive': +omega_des_mag,
                'recommended_cmd_positive': +cmd_pos_mag,
            })

        with open(self.inverse_path, 'w') as f:
            w = csv.writer(f)
            w.writerow([
                'desired_curvature_1_per_m',
                'desired_omega_negative_rad_s', 'recommended_cmd_negative_rad_s',
                'desired_omega_positive_rad_s', 'recommended_cmd_positive_rad_s'
            ])
            for r in inverse_rows:
                w.writerow([
                    r['desired_curvature'],
                    r['desired_omega_negative'], r['recommended_cmd_negative'],
                    r['desired_omega_positive'], r['recommended_cmd_positive']
                ])

        summary = {
            'version': 'V2_monotone_staircase',
            'v_ref': self.v_ref,
            'linear_cmd': self.v_cmd,
            'negative_sequence': self.neg_sequence,
            'positive_sequence': self.pos_sequence,
            'prezero_min': self.prezero_min,
            'prezero_max': self.prezero_max,
            'zero_reset_min': self.zero_reset_min,
            'zero_reset_max': self.zero_reset_max,
            'min_settle': self.min_settle,
            'max_settle': self.max_settle,
            'measure_duration': self.measure_duration,
            'stability_window': self.stability_window,
            'stability_std_max': self.stability_std_max,
            'stability_slope_max': self.stability_slope_max,
            'negative_affine': {
                'actual_equals_g_times_cmd_plus_b': True,
                'g': g_neg, 'b': b_neg, 'r2': r2_neg,
                'origin_constrained_gain': g0_neg,
            },
            'positive_affine': {
                'actual_equals_g_times_cmd_plus_b': True,
                'g': g_pos, 'b': b_pos, 'r2': r2_pos,
                'origin_constrained_gain': g0_pos,
            },
            'segments': self.segment_results,
            'inverse_table': inverse_rows,
            'files': {
                'raw_csv': self.raw_path,
                'segment_csv': self.segment_path,
                'inverse_csv': self.inverse_path,
            }
        }
        with open(self.json_path, 'w') as f:
            json.dump(summary, f, indent=2)

        rospy.loginfo('================ YAW CALIBRATION V2 SUMMARY ===============')
        rospy.loginfo('NEGATIVE: actual = %.5f * cmd %+.5f | R2=%.6f | origin gain=%.5f',
                      g_neg, b_neg, r2_neg, g0_neg)
        rospy.loginfo('POSITIVE: actual = %.5f * cmd %+.5f | R2=%.6f | origin gain=%.5f',
                      g_pos, b_pos, r2_pos, g0_pos)
        rospy.loginfo('Recommended actuator commands for desired ACTUAL yaw rates:')
        for r in inverse_rows:
            rospy.loginfo('  |u|=%.2f 1/m -> omega_des=+/-%.3f : cmd_neg=%+.4f, cmd_pos=%+.4f',
                          r['desired_curvature'], abs(r['desired_omega_positive']),
                          r['recommended_cmd_negative'], r['recommended_cmd_positive'])
        rospy.loginfo('Segment CSV: %s', self.segment_path)
        rospy.loginfo('Inverse table: %s', self.inverse_path)
        rospy.loginfo('JSON calibration: %s', self.json_path)
        rospy.loginfo('Raw CSV: %s', self.raw_path)
        rospy.loginfo('===========================================================')

    def abort(self, reason):
        if self.aborted or self.completed:
            return
        self.aborted = True
        self.abort_reason = reason
        self.state = 'ABORTED'
        rospy.logerr('CALIBRATION V2 ABORTED: %s', reason)
        self.stop_vehicle()

    def log_raw(self, stability=None):
        if stability is None:
            stability = {'n': 0, 'mean': float('nan'), 'std': float('nan'), 'slope': float('nan')}

        if self.state == 'PLATEAU' and self.segment_start_stamp is not None:
            seg_elapsed = self.pose_stamp - self.segment_start_stamp
        elif self.state in ('PREZERO', 'ZERO_RESET') and self.state_start_stamp is not None:
            seg_elapsed = self.pose_stamp - self.state_start_stamp
        else:
            seg_elapsed = 0.0

        self.raw_writer.writerow([
            rospy.Time.now().to_sec(),
            self.pose_stamp if self.pose_stamp is not None else '',
            self.pose_stamp_source, self.pose_seq, self.pose_dt,
            self.state, self.side if self.side is not None else '',
            self.global_segment_index, self.side_index,
            seg_elapsed, int(bool(self.measurement_started)), self.measurement_reason,
            self.last_cmd_v, self.last_cmd_omega, self.previous_cmd_omega,
            self.x, self.y, math.degrees(self.yaw), math.degrees(self.yaw_unwrapped),
            self.odom_speed, self.odom_yaw_rate,
            stability.get('n', 0), stability.get('mean', float('nan')),
            stability.get('std', float('nan')), stability.get('slope', float('nan')),
            int(bool(self.arena_safe())),
        ])
        self.raw_rows_since_flush += 1
        if self.raw_rows_since_flush >= 25:
            self.raw_file.flush()
            self.raw_rows_since_flush = 0

    def process_fresh_pose(self):
        if not self.arena_safe():
            self.abort('Arena safety boundary reached: x={:.3f}, y={:.3f}'.format(self.x, self.y))
            return

        current_pose = {
            'stamp': self.pose_stamp,
            'x': self.x,
            'y': self.y,
            'yaw': self.yaw,
            'yaw_unwrapped': self.yaw_unwrapped,
        }

        if self.state in ('WAIT_POSE', 'APPROACH'):
            self.state = 'APPROACH'
            v, omega = self.approach_command()
            self.publish_cmd(v, omega)

            if self.prev_fresh_pose is not None:
                x0 = self.prev_fresh_pose['x']
                x1 = current_pose['x']
                if x0 > self.start_x and x1 <= self.start_x and x1 < x0:
                    denom = x0 - x1
                    alpha = (x0 - self.start_x) / denom if abs(denom) > 1e-9 else 1.0
                    alpha = self.clamp(alpha, 0.0, 1.0)
                    t0 = self.prev_fresh_pose['stamp']
                    t1 = current_pose['stamp']
                    crossing_stamp = t0 + alpha * (t1 - t0)
                    self.start_after_crossing(crossing_stamp)
                    self.publish_cmd(self.v_cmd, 0.0)

            self.log_raw()

        elif self.state == 'PREZERO':
            self.publish_cmd(self.v_cmd, 0.0)
            elapsed = self.pose_stamp - self.state_start_stamp
            self.segment_samples.append(self.make_sample(elapsed))
            stability = self.zero_stable(self.segment_samples, self.pose_stamp)
            self.log_raw(stability)

            if elapsed >= self.prezero_min and stability['stable']:
                rospy.loginfo('PREZERO settled at %.3f s: odom mean=%+.4f, std=%.4f, slope=%+.4f',
                              elapsed, stability['mean'], stability['std'], stability['slope'])
                self.start_plateau('NEG', 0, self.neg_sequence[0], self.pose_stamp)
            elif elapsed >= self.prezero_max:
                rospy.logwarn('PREZERO stability timeout at %.3f s; continuing. mean=%+.4f std=%.4f slope=%+.4f',
                              elapsed, stability['mean'], stability['std'], stability['slope'])
                self.start_plateau('NEG', 0, self.neg_sequence[0], self.pose_stamp)

        elif self.state == 'ZERO_RESET':
            self.publish_cmd(self.v_cmd, 0.0)
            elapsed = self.pose_stamp - self.state_start_stamp
            self.segment_samples.append(self.make_sample(elapsed))
            stability = self.zero_stable(self.segment_samples, self.pose_stamp)
            self.log_raw(stability)

            if elapsed >= self.zero_reset_min and stability['stable']:
                rospy.loginfo('ZERO RESET settled at %.3f s: odom mean=%+.4f, std=%.4f, slope=%+.4f',
                              elapsed, stability['mean'], stability['std'], stability['slope'])
                self.start_plateau('POS', 0, self.pos_sequence[0], self.pose_stamp)
            elif elapsed >= self.zero_reset_max:
                rospy.logwarn('ZERO RESET stability timeout at %.3f s; continuing. mean=%+.4f std=%.4f slope=%+.4f',
                              elapsed, stability['mean'], stability['std'], stability['slope'])
                self.start_plateau('POS', 0, self.pos_sequence[0], self.pose_stamp)

        elif self.state == 'PLATEAU':
            if self.pose_stamp - self.cal_start_stamp > self.max_total_time:
                self.abort('Exceeded max_total_time {:.2f} s'.format(self.max_total_time))
                return

            self.publish_cmd(self.v_cmd, self.current_cmd_omega)
            seg_elapsed = self.pose_stamp - self.segment_start_stamp
            sample = self.make_sample(seg_elapsed)
            self.segment_samples.append(sample)
            stability = self.stability_metrics(self.segment_samples, self.pose_stamp)

            if not self.measurement_started:
                if seg_elapsed >= self.min_settle and stability['stable']:
                    self.begin_measurement('stable')
                elif seg_elapsed >= self.max_settle:
                    self.begin_measurement('settle_timeout')
                    rospy.logwarn('  settle timeout: mean=%+.4f std=%.4f slope=%+.4f',
                                  stability['mean'], stability['std'], stability['slope'])

            self.log_raw(stability)

            if self.measurement_started and self.pose_stamp - self.measure_start_stamp >= self.measure_duration:
                self.finish_current_plateau(self.pose_stamp)

        self.prev_fresh_pose = current_pose

    def run(self):
        rospy.loginfo('Waiting for NOKOV pose...')
        try:
            rospy.wait_for_message(self.pose_topic, PoseStamped, timeout=5.0)
        except rospy.ROSException:
            rospy.logerr('No NOKOV pose received. Exiting.')
            return

        rate = rospy.Rate(100)
        while not rospy.is_shutdown() and not self.completed and not self.aborted:
            if (self.pose_received and self.last_pose_receipt_wall is not None and
                    self.state not in ('WAIT_POSE', 'DONE', 'ABORTED')):
                pose_age = rospy.Time.now().to_sec() - self.last_pose_receipt_wall
                if pose_age > self.pose_watchdog:
                    self.abort('NOKOV pose watchdog exceeded: {:.3f} s'.format(pose_age))
                    break

            if self.pose_seq != self.last_processed_pose_seq:
                self.last_processed_pose_seq = self.pose_seq
                self.process_fresh_pose()

            rate.sleep()

        if self.completed:
            rospy.loginfo('Calibration V2 completed successfully; vehicle stopped.')
        elif self.aborted:
            rospy.logerr('Calibration V2 did not complete. Raw CSV retained: %s', self.raw_path)

    def shutdown_hook(self):
        try:
            self.publish_cmd(0.0, 0.0)
        except Exception:
            pass
        try:
            if not self.raw_file.closed:
                self.raw_file.flush()
                self.raw_file.close()
                rospy.loginfo('Raw yaw calibration V2 CSV saved to: %s', self.raw_path)
        except Exception:
            pass


if __name__ == '__main__':
    try:
        YawRateCurvatureCalibrationV2().run()
    except rospy.ROSInterruptException:
        pass

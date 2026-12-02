#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""麦克纳姆底盘的 TCST A 组 0.40 m/s 过门实验。

在已启动动捕和底盘驱动的 ROS 1 环境中运行 python3 mec_gate_A_040.py。
默认车名 car6，发送 Twist 的 linear.x 和 angular.z，linear.y 恒为零。
默认摆车位置为标记点 (-2.048, -1.694) m，动捕航向读数约为 76°。
越过起跑线 (-2.00, -1.50) m 后开始计时。门中心为 (2.40, 1.15) m，
门法向为 5°，目标过门时间为 14.20 s。

默认直接使用原始动捕航向。参考速度和速度指令均为 0.400 m/s。
交接和捕获时长分别为 0.30 s 和 1.80 s，对应阿克曼 A 组工况。
_odom_topic 可选，用于记录里程计数据。

ALIGN 闭环控制到首次过门，过门后角速度归零并继续行驶 1 s。
日志写入 ~/tcst_mec_a_logs/，可用 _log_dir 覆盖。
"""

from __future__ import annotations

import csv
import json
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Config:
    car_name: str = "car6"
    pose_topic: str = "/vrpn_client_node/car6/pose"
    cmd_vel_topic: str = "/car6/cmd_vel"
    odom_topic: str = ""
    log_dir: str = "~/tcst_mec_a_logs"
    test_mode: str = "gate"
    loop_hz: float = 50.0
    pose_watchdog_s: float = 0.10
    first_pose_timeout_s: float = 8.0
    approach_timeout_s: float = 8.0
    late_crossing_timeout_s: float = 0.70

    start_marker_x_m: float = -2.00
    start_marker_y_m: float = -1.50
    start_heading_deg: float = 76.0
    nominal_preroll_m: float = 0.20
    staging_lateral_tol_m: float = 0.060
    staging_heading_tol_deg: float = 6.0
    start_lateral_tol_m: float = 0.060
    start_heading_tol_deg: float = 6.0
    approach_line_gain: float = 0.8
    approach_heading_gain: float = 1.2

    target_marker_x_m: float = 2.40
    target_marker_y_m: float = 1.15
    target_heading_deg: float = 5.0
    target_time_s: float = 14.20
    speed_ref_mps: float = 0.400
    speed_cmd_feedforward_mps: float = 0.404
    mocap_yaw_offset_deg: float = 0.0
    kinematic_offset_m: float = 0.0

    k: float = 1.68
    ell_m: float = 0.30
    handover_s: float = 0.30
    capture_s: float = 1.80
    capture_exponent: float = 0.68
    hold_gain: float = 1.0
    smooth_y_m: float = 0.20
    smooth_q: float = 0.15
    resource_scale_m: float = 1.0
    hold_resource_target_m: float = 0.65
    hold_resource_gain_per_s: float = 3.0
    min_gate_y_m: float = 0.003
    alignment_rate_per_s: float = 1.60
    align_course_offset_deg: float = 0.0

    alignment_bridge_s: float = 0.16
    coast_after_crossing_s: float = 1.0
    align_time_trim: bool = False
    align_time_trim_gain_per_s: float = 0.8
    align_time_trim_max_fraction: float = 0.06

    calibration_heading_deg: float = 0.0
    calibration_distance_m: float = 1.0
    calibration_settle_distance_m: float = 0.25
    calibration_static_s: float = 0.60

    @classmethod
    def from_ros(cls, ros):
        car_name = ros.get_param("~car_name", cls.car_name)
        if not isinstance(car_name, str) or not car_name.strip("/"):
            raise ValueError("car_name must be a nonempty ROS name")
        car_name = car_name.strip("/")
        topics = {
            "pose_topic": f"/vrpn_client_node/{car_name}/pose",
            "cmd_vel_topic": f"/{car_name}/cmd_vel",
        }
        parameters = {
            f.name: ros.get_param("~" + f.name, topics.get(f.name, f.default))
            for f in fields(cls) if f.name != "car_name"
        }
        if parameters["test_mode"] == "straight" and not ros.has_param("~calibration_heading_deg"):
            raise ValueError("Set _calibration_heading_deg to the known physical heading")
        config = cls(car_name=car_name, **parameters)
        config.validate()
        return config

    def validate(self):
        if self.test_mode not in ("gate", "straight"):
            raise ValueError("test_mode must be 'gate' or 'straight'")
        if not isinstance(self.align_time_trim, bool):
            raise ValueError("align_time_trim must be a boolean")
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(item.default, float) and (
                not isinstance(value, (int, float)) or not math.isfinite(value)
            ):
                raise ValueError(f"{item.name} must be a finite number")
        positive = (
            self.loop_hz, self.pose_watchdog_s, self.first_pose_timeout_s,
            self.approach_timeout_s, self.late_crossing_timeout_s,
            self.nominal_preroll_m, self.staging_lateral_tol_m,
            self.staging_heading_tol_deg, self.start_lateral_tol_m,
            self.start_heading_tol_deg, self.speed_ref_mps,
            self.speed_cmd_feedforward_mps, self.ell_m, self.handover_s,
            self.capture_s, self.hold_gain, self.smooth_y_m, self.smooth_q,
            self.resource_scale_m, self.hold_resource_gain_per_s,
            self.min_gate_y_m, self.alignment_rate_per_s, self.alignment_bridge_s,
            self.coast_after_crossing_s, self.align_time_trim_gain_per_s,
            self.calibration_settle_distance_m, self.calibration_static_s,
        )
        if min(positive) <= 0 or self.kinematic_offset_m < 0:
            raise ValueError("Durations, speed and margins must be positive")
        if self.hold_resource_target_m <= self.ell_m:
            raise ValueError("The holding reserve target must exceed ell")
        if not 0.0 < self.align_time_trim_max_fraction < 1.0:
            raise ValueError("align_time_trim_max_fraction must lie in (0, 1)")
        if abs(self.align_course_offset_deg) >= 90.0:
            raise ValueError("ALIGN course offset must be within (-90, 90) degrees")
        if self.calibration_distance_m <= self.calibration_settle_distance_m:
            raise ValueError("Calibration distance must exceed the run-up distance")
        if (
            not 5.0 / 3.0 < self.k < 2.0
            or not 0.5 < self.capture_exponent < 1.0
            or self.target_time_s <= self.handover_s + self.capture_s
        ):
            raise ValueError("Incompatible k, capture exponent or target time")


@dataclass(frozen=True)
class Pose:
    stamp: float
    x: float
    y: float
    yaw: float
    raw_yaw: float | None = None

    @property
    def measured_yaw(self):
        return self.yaw if self.raw_yaw is None else self.raw_yaw


@dataclass(frozen=True)
class Gate:
    x: float
    y: float
    psi: float
    Y: float
    Q: float
    clock: float
    F: float | None


@dataclass(frozen=True)
class Steering:
    omega: float = 0.0
    rate: float = 0.0
    u: float | None = None
    u_restore: float | None = None


def direction(deg):
    angle = math.radians(deg)
    return math.cos(angle), math.sin(angle)


def project(dx, dy, heading):
    hx, hy = heading
    return hx * dx + hy * dy, -hy * dx + hx * dy


def wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def fit_velocity(poses, points):
    start = poses[0].stamp
    times = [p.stamp - start for p in poses]
    mean = sum(times) / len(times)
    centered = [t - mean for t in times]
    spread = sum(t * t for t in centered)
    vx = sum(t * x for t, (x, _) in zip(centered, points)) / spread
    vy = sum(t * y for t, (_, y) in zip(centered, points)) / spread
    return vx, vy


def mean_raw_yaw(poses):
    ref = poses[0].measured_yaw
    return wrap(ref + sum(wrap(p.measured_yaw - ref) for p in poses) / len(poses))


def crossing_pose(prev, cur, a, b):
    if prev is None or not a > 0.0 >= b:
        return None
    r = a / (a - b)
    return Pose(prev.stamp + r * (cur.stamp - prev.stamp),
                prev.x + r * (cur.x - prev.x),
                prev.y + r * (cur.y - prev.y),
                wrap(prev.yaw + r * wrap(cur.yaw - prev.yaw)),
                wrap(prev.measured_yaw + r * wrap(cur.measured_yaw - prev.measured_yaw)))


def smoothstep(r):
    return r**3 * (10.0 - 15.0 * r + 6.0 * r**2)


def smoothstep_prime(r):
    return 30.0 * r**2 * (1.0 - r)**2


def smoothstep_second(r):
    return 60.0 * r * (1.0 - r) * (1.0 - 2.0 * r)


def transition_poly(r):
    return r * (1.0 - r)**3 * (3.0 * r + 1.0)


def transition_poly_prime(r):
    return (1.0 - r)**2 * (1.0 - 3.0 * r) * (1.0 + 5.0 * r)


def bridge_correction(dt, duration, entry):
    r = min(1.0, max(0.0, dt / duration))
    w = entry.omega * (1.0 - smoothstep(r)) + duration * entry.rate * transition_poly(r)
    wd = -entry.omega * smoothstep_prime(r) / duration + entry.rate * transition_poly_prime(r)
    return Steering(w, wd)


def gate_rate(g, c):
    return -c.speed_ref_mps * (c.k - 1.0) * math.sin(g.psi)**2 / g.y


def gate_rate_derivative(g, c, omega):
    v = c.speed_ref_mps
    return -v * (c.k - 1.0) * (
        math.sin(2.0 * g.psi) * omega / g.y + v * math.sin(g.psi)**3 / g.y**2
    )


def resource_coefficient(Q, c):
    return 0.5 * c.speed_ref_mps * (1.0 + c.k / ((2.0 - c.k) * Q**2))


def capture_lower_bound(e, Y, q_low, q_high, F, c):
    """Sufficient bound F_c, also usable for a conservative entry enclosure."""
    v, tau, k = c.speed_ref_mps, c.capture_s, c.k
    if Y <= v * tau or q_low <= 0.0:
        return None
    if e >= 0.0:
        a = k * v / (Y - v * tau)
        return F + v * e / 2.0 + k * v * e / (
            2.0 * (2.0 - k) * q_high * (q_high + a * e)
        )

    m = min(q_high, 1.0)
    y_min = Y - v * tau * 2.0 * m / (1.0 + m**2)
    a = k * v / y_min
    drift = 2.0 * v * (k - 1.0) * q_high**2 / (y_min * (1.0 + q_high**2))
    q_s = q_low - drift * tau
    q_min = q_s + a * e
    if min(q_s, q_min) <= 0.0:
        return None
    return F + v * e / 2.0 + k * v * e / (2.0 * (2.0 - k) * q_s * q_min)


def event_lower_bound(g, mismatch, c):
    """Pre-handover bound for logging. Actual admission is at capture entry."""
    v, d = c.speed_ref_mps, c.handover_s
    y_min = g.Y - v * d
    if y_min <= v * c.capture_s or g.x <= v * (d + c.capture_s):
        return None
    w_max = v * (c.k - 1.0) / y_min + abs(mismatch.omega) + 16.0 * d * abs(mismatch.rate) / 81.0
    heading = math.copysign(1.0, g.y) * g.psi
    lo, hi = heading - d * w_max, heading + d * w_max
    if lo <= 0.0 or hi >= math.pi:
        return None
    q_lo, q_hi = math.tan(lo / 2.0), math.tan(hi / 2.0)
    e_clock = (g.Y + v * d) * (1.0 + q_hi**2) / (2.0 * c.k * v) * (
        abs(mismatch.omega) * d / 2.0 + abs(mismatch.rate) * d**2 / 10.0
    )
    e = c.target_time_s - g.clock - e_clock
    F = g.F - resource_coefficient(q_lo, c) * e_clock
    return capture_lower_bound(e, y_min, q_lo, q_hi, F, c)


def clock_steering(g, u, c):
    gain = c.k * c.speed_ref_mps * (1.0 + math.cos(g.psi)) / g.y
    return gate_rate(g, c) + gain * u, gain


def steering_derivative(g, w, gain, u, u_dot, c):
    v = c.speed_ref_mps
    gain_dot = c.k * v * (
        -math.sin(g.psi) * w / g.y + (1.0 + math.cos(g.psi)) * v * math.sin(g.psi) / g.y**2
    )
    return gate_rate_derivative(g, c, w) + gain_dot * u + gain * u_dot


def capture_command(g, elapsed, alpha, c):
    r = min(1.0, max(0.0, elapsed / c.capture_s))
    e = c.target_time_s - g.clock
    b = c.capture_exponent
    e_signed = math.copysign(abs(e)**b, e)
    a = alpha * smoothstep_prime(r)
    u = a * e_signed
    u_dot = alpha * smoothstep_second(r) * e_signed / c.capture_s - (
        b * a**2 * math.copysign(abs(e)**(2.0 * b - 1.0), e)
    )
    w, gain = clock_steering(g, u, c)
    return Steering(w, steering_derivative(g, w, gain, u, u_dot, c), u)


def smooth_positive_part(x, width):
    """Positive part with a continuous derivative at zero and width."""
    if x <= 0.0:
        return 0.0, 0.0
    if x < width:
        return x * x / (2.0 * width), x / width
    return x - width / 2.0, 1.0


def holding_command(g, c):
    e = c.target_time_s - g.clock
    gy = g.Y / (g.Y + c.smooth_y_m)
    gq = g.Q**2 / (g.Q**2 + c.smooth_q**2)
    width = (c.hold_resource_target_m - c.ell_m) / 4.0
    if e < 0.0:
        reserve, slope = smooth_positive_part(g.F - c.ell_m, width)
        gamma = -math.expm1(-reserve / c.resource_scale_m)
        gamma_F = (1.0 - gamma) * slope / c.resource_scale_m
    else:
        gamma, gamma_F = 1.0, 0.0
    restore, restore_slope = smooth_positive_part(c.hold_resource_target_m - g.F, width)
    coefficient = resource_coefficient(g.Q, c)
    u_restore = c.hold_resource_gain_per_s * restore / coefficient
    u = c.hold_gain * gy * gq * gamma * e + u_restore
    w, gain = clock_steering(g, u, c)
    Y_dot = -2.0 * c.speed_ref_mps * g.Q / (1.0 + g.Q**2)
    Q_dot = math.copysign(0.5 * (1.0 + g.Q**2), g.y) * w
    gy_dot = c.smooth_y_m * Y_dot / (g.Y + c.smooth_y_m)**2
    gq_dot = 2.0 * g.Q * c.smooth_q**2 * Q_dot / (g.Q**2 + c.smooth_q**2)**2
    F_dot = coefficient * u
    gamma_dot = gamma_F * F_dot
    coefficient_dot = -c.speed_ref_mps * c.k * Q_dot / ((2.0 - c.k) * g.Q**3)
    u_restore_dot = (-c.hold_resource_gain_per_s * restore_slope * F_dot
                     - u_restore * coefficient_dot) / coefficient
    u_dot = c.hold_gain * (
        ((gy_dot * gq + gy * gq_dot) * gamma + gy * gq * gamma_dot) * e - gy * gq * gamma * u
    ) + u_restore_dot
    return Steering(w, steering_derivative(g, w, gain, u, u_dot, c), u, u_restore)


def alignment_yaw_rate_derivative(g, omega, c):
    rate = c.alignment_rate_per_s
    return -rate**2 * math.sin(g.psi) - 2.0 * rate * omega


def alignment_yaw_rate(g, c):
    rate = c.alignment_rate_per_s
    beta = math.radians(c.align_course_offset_deg)
    # The shifted approach line meets the gate center with the commanded body heading.
    lateral = g.y * math.cos(beta) - g.x * math.sin(beta)
    return rate**2 / c.speed_ref_mps * lateral - 2.0 * rate * g.psi


class ExperimentA:
    """Pose-synchronous controller. Only the ROS wrapper sends commands."""

    def __init__(self, config):
        config.validate()
        self.c = config
        self.start_h = direction(config.start_heading_deg)
        self.goal_h = direction(config.target_heading_deg)
        self.start_yaw = math.radians(config.start_heading_deg)
        self.goal_yaw = math.radians(config.target_heading_deg)
        self.goal_cx = config.target_marker_x_m - config.kinematic_offset_m * self.goal_h[0]
        self.goal_cy = config.target_marker_y_m - config.kinematic_offset_m * self.goal_h[1]
        self.mode = "WAIT_POSE"
        self.phase_stamp = None
        self.start_stamp = None
        self.nominal_alignment_stamp = None
        self.stop_stamp = None
        self.stop_due_stamp = None
        self.previous = None
        self.pose_speed = None
        self.approach_samples = deque(maxlen=max(4, math.ceil(0.4 * config.loop_hz) + 2))
        self.preroll = None
        self.calibration_origin = None
        self.calibration_samples = []
        self.calibration_offset = None
        self.calibration = None
        self.command = Steering()
        self.handover_mismatch = Steering()
        self.alignment_mismatch = Steering()
        self.capture_alpha = 0.0
        self.crossing = None
        self.events = []
        self.outcome = None
        self.exit_mode = None
        self.peak_omega = 0.0
        self.event_F_bound = None
        self.capture_F_bound = None
        self.capture_Fc = None
        self.align_speed_fraction = 0.0

    @property
    def finished(self):
        return self.mode in ("DONE", "ABORT")

    @property
    def speed_command(self):
        if self.mode in ("WAIT_POSE", "CAL_STATIC", "DONE", "ABORT"):
            return 0.0
        return self.c.speed_cmd_feedforward_mps * (1.0 + self.align_speed_fraction)

    def elapsed(self, stamp):
        return None if self.start_stamp is None else stamp - self.start_stamp

    def change(self, mode, stamp, **details):
        self.mode, self.phase_stamp = mode, stamp
        self.events.append(dict(mode=mode, stamp=stamp, t_s=self.elapsed(stamp), **details))

    def end(self, mode, reason, now, **details):
        if not self.finished:
            self.command = Steering()
            self.outcome, self.stop_stamp = reason, now
            self.change(mode, now, reason=reason, **details)

    def marker_gate(self, p):
        return project(self.c.target_marker_x_m - p.x, self.c.target_marker_y_m - p.y, self.goal_h)

    def start_line(self, p):
        return project(p.x - self.c.start_marker_x_m, p.y - self.c.start_marker_y_m, self.start_h)

    def kin_point(self, p):
        d = self.c.kinematic_offset_m
        return p.x - d * math.cos(p.yaw), p.y - d * math.sin(p.yaw)

    def geometry(self, p, elapsed):
        px, py = self.kin_point(p)
        x, y = project(self.goal_cx - px, self.goal_cy - py, self.goal_h)
        psi = wrap(p.yaw - self.goal_yaw)
        q = math.tan(psi / 2.0)
        Y, Q = abs(y), math.copysign(1.0, y) * q
        clock = elapsed + (x + y * q / self.c.k) / self.c.speed_ref_mps
        F = None
        if Q > 1e-9 and Y > 0.0:
            F = x + Y * Q / (2.0 * self.c.k) - Y / (2.0 * (2.0 - self.c.k) * Q)
        return Gate(x, y, psi, Y, Q, clock, F)

    def compatible(self, g):
        return g.x > 0.0 and g.Y >= self.c.min_gate_y_m and g.F is not None and math.isfinite(g.F)

    def approach(self, p, cross_track):
        c = self.c
        psi = wrap(p.yaw - self.start_yaw)
        w = c.approach_heading_gain * wrap(-c.approach_line_gain * cross_track - psi)
        dy = c.speed_ref_mps * math.sin(psi) + c.kinematic_offset_m * w * math.cos(psi)
        return Steering(w, -c.approach_heading_gain * (c.approach_line_gain * dy + w))

    def straight_calibration(self, p, now):
        c = self.c
        known_yaw = math.radians(c.calibration_heading_deg)
        if self.mode == "WAIT_POSE":
            self.calibration_origin = p
            self.change("CAL_STATIC", p.stamp)
        origin = self.calibration_origin
        dx, dy = p.x - origin.x, p.y - origin.y
        samples = self.calibration_samples

        if self.mode == "CAL_STATIC":
            if math.hypot(dx, dy) > 0.015:
                self.end("ABORT", "vehicle moved during the static yaw measurement", now)
                return
            samples.append(p)
            if p.stamp - self.phase_stamp < c.calibration_static_s:
                return
            average = mean_raw_yaw(samples)
            scatter = max(abs(wrap(s.measured_yaw - average)) for s in samples)
            if len(samples) < 5 or scatter > math.radians(1.0):
                self.end("ABORT", "static yaw samples are sparse or unstable", now)
                return
            self.calibration_offset = wrap(known_yaw - average)
            self.calibration_origin = p
            samples.clear()
            self.change("CAL_DRIVE", p.stamp, raw_static_yaw_deg=math.degrees(average),
                        mocap_yaw_offset_deg=math.degrees(self.calibration_offset))
            return

        along, lateral = project(dx, dy, direction(c.calibration_heading_deg))
        if along < -0.05 or abs(lateral) > 0.20:
            self.end("ABORT", "straight calibration left the test lane", now)
            return
        if along >= c.calibration_settle_distance_m:
            samples.append(p)
        if along < c.calibration_distance_m:
            return
        if len(samples) < 5 or samples[-1].stamp - samples[0].stamp < 0.30:
            self.end("ABORT", "too few steady samples for straight calibration", now)
            return

        vx, vy = fit_velocity(samples, [(s.x, s.y) for s in samples])
        speed = math.hypot(vx, vy)
        if speed < 0.05:
            self.end("ABORT", "straight calibration speed too small", now)
            return
        body = wrap(mean_raw_yaw(samples) + self.calibration_offset)
        course = math.atan2(vy, vx)
        forward, sideways = project(vx, vy, (math.cos(body), math.sin(body)))
        self.calibration = dict(
            mocap_yaw_offset_deg=math.degrees(self.calibration_offset),
            steady_speed_mps=speed, steady_forward_speed_mps=forward,
            steady_left_speed_mps=sideways,
            motion_heading_deg=math.degrees(course), body_heading_deg=math.degrees(body),
            course_minus_body_deg=math.degrees(wrap(course - body)),
            drive_yaw_change_deg=math.degrees(wrap(p.measured_yaw - origin.measured_yaw)),
            suggested_speed_cmd_mps=c.speed_cmd_feedforward_mps * c.speed_ref_mps / speed,
            steady_samples=len(samples),
        )
        self.end("DONE", "straight_calibration_finished", now, **self.calibration)

    def preroll_diagnostics(self, at_line):
        result = dict(
            start_lateral_error_m=self.start_line(at_line)[1],
            start_yaw_error_deg=math.degrees(wrap(at_line.yaw - self.start_yaw)),
            start_raw_yaw_deg=math.degrees(at_line.measured_yaw),
            start_yaw_deg=math.degrees(at_line.yaw),
        )
        poses = [p for p in self.approach_samples if 0.0 < at_line.stamp - p.stamp <= 0.32]
        poses.append(at_line)
        if len(poses) < 4 or at_line.stamp - poses[0].stamp < 0.12:
            return result

        vx, vy = fit_velocity(poses, [self.kin_point(p) for p in poses])
        speed = math.hypot(vx, vy)
        result["preroll_speed_mps"] = speed
        if speed > 0.05:
            course = math.atan2(vy, vx)
            result.update(preroll_motion_heading_deg=math.degrees(course),
                          preroll_estimated_yaw_offset_deg=math.degrees(wrap(course - mean_raw_yaw(poses))))
        return result

    def activate(self, at_line, now):
        c = self.c
        self.preroll = self.preroll_diagnostics(at_line)
        e_y = self.preroll["start_lateral_error_m"]
        e_psi = self.preroll["start_yaw_error_deg"]
        if abs(e_y) > c.start_lateral_tol_m or abs(e_psi) > c.start_heading_tol_deg:
            self.end("ABORT", f"start-line mismatch y={e_y:+.3f} m yaw={e_psi:+.2f} deg",
                     now, **self.preroll)
            return
        g = self.geometry(at_line, 0.0)
        if not self.compatible(g):
            self.end("ABORT", "incompatible gate state at the start line", now)
            return
        self.start_stamp = at_line.stamp
        inherited = self.command
        self.handover_mismatch = Steering(
            inherited.omega - gate_rate(g, c),
            inherited.rate - gate_rate_derivative(g, c, inherited.omega),
        )
        self.event_F_bound = event_lower_bound(g, self.handover_mismatch, c)
        self.change("HANDOVER", at_line.stamp, marker_x_m=at_line.x, marker_y_m=at_line.y,
                    yaw_deg=math.degrees(at_line.yaw), omega_in_rad_s=inherited.omega,
                    omega_dot_in_rad_s2=inherited.rate, event_F_lower_m=self.event_F_bound)

    def enter_alignment(self, p, g, now, reason):
        x_m = self.marker_gate(p)[0]
        time_error = self.elapsed(p.stamp) + x_m / self.c.speed_ref_mps - self.c.target_time_s
        details = dict(x_kin_m=g.x, Y_m=g.Y, Q=g.Q, F_m=g.F, Theta_s=g.clock,
                       longitudinal_time_error_s=time_error)
        if x_m <= 0.0 or abs(g.psi) >= math.pi / 2.0:
            self.end("ABORT", "terminal state cannot approach the gate plane", now, **details)
            return
        inherited = self.command
        self.alignment_mismatch = Steering(
            inherited.omega - alignment_yaw_rate(g, self.c),
            inherited.rate - alignment_yaw_rate_derivative(g, inherited.omega, self.c),
        )
        self.change("ALIGN", p.stamp, reason=reason, **details)

    def observe_crossing(self, prev, p, now):
        a, b = self.marker_gate(prev)[0], self.marker_gate(p)[0]
        at_gate = crossing_pose(prev, p, a, b)
        if at_gate is None:
            return
        t = self.elapsed(at_gate.stamp)
        self.crossing = dict(
            stamp=at_gate.stamp, t_s=t, time_error_s=t - self.c.target_time_s,
            marker_x_m=at_gate.x, marker_y_m=at_gate.y,
            lateral_error_m=self.marker_gate(at_gate)[1],
            yaw_deg=math.degrees(at_gate.yaw),
            yaw_raw_deg=math.degrees(at_gate.measured_yaw),
            heading_error_deg=math.degrees(wrap(at_gate.yaw - self.goal_yaw)),
            from_mode=self.mode,
        )
        if self.mode not in ("HOLD", "ALIGN"):
            self.end("ABORT", "crossed the gate before completing capture", now)
            return
        self.exit_mode = "closed_loop_crossing"
        self.stop_due_stamp = at_gate.stamp + self.c.coast_after_crossing_s
        self.command = Steering()
        self.change("POST_CROSS", at_gate.stamp, from_mode=self.crossing["from_mode"],
                    reason=self.exit_mode,
                    time_error_s=self.crossing["time_error_s"],
                    lateral_error_m=self.crossing["lateral_error_m"],
                    heading_error_deg=self.crossing["heading_error_deg"])

    def process_pose(self, p, now):
        prev = self.previous
        if self.finished or (prev is not None and p.stamp <= prev.stamp):
            return False
        self.previous = p
        if prev is not None:
            cx, cy = self.kin_point(p)
            px, py = self.kin_point(prev)
            self.pose_speed = math.hypot(cx - px, cy - py) / (p.stamp - prev.stamp)

        c = self.c
        if c.test_mode == "straight":
            self.straight_calibration(p, now)
            return True
        along, lateral = self.start_line(p)
        if self.mode == "WAIT_POSE":
            yaw_error = math.degrees(wrap(p.yaw - self.start_yaw))
            if (along >= 0.0 or abs(lateral) > c.staging_lateral_tol_m
                    or abs(yaw_error) > c.staging_heading_tol_deg):
                reason = (f"staging mismatch along={along:+.3f} m "
                          f"y={lateral:+.3f} m yaw={yaw_error:+.2f} deg")
                self.end("ABORT", reason, now, start_along_m=along,
                         start_lateral_error_m=lateral, start_yaw_error_deg=yaw_error)
                return True
            self.change("APPROACH", p.stamp)

        if self.mode == "APPROACH":
            self.approach_samples.append(p)
            start = crossing_pose(prev, p, -self.start_line(prev)[0], -along) if prev else None
            if start is None:
                self.command = self.approach(p, lateral)
                return True
            self.activate(start, now)
            if self.finished:
                return True

        if self.crossing is None and prev is not None:
            self.observe_crossing(prev, p, now)
        if self.finished or self.mode == "POST_CROSS":
            return True

        g = self.geometry(p, self.elapsed(p.stamp))
        dt = p.stamp - self.phase_stamp
        if self.mode in ("HANDOVER", "CAPTURE") and not self.compatible(g):
            self.end("ABORT", "incompatible gate state during handover or capture", now)
            return True
        if self.mode == "HANDOVER":
            if dt + 1e-9 < c.handover_s:
                a = bridge_correction(dt, c.handover_s, self.handover_mismatch)
                w = gate_rate(g, c) + a.omega
                self.command = Steering(w, gate_rate_derivative(g, c, w) + a.rate)
                return True
            e0 = c.target_time_s - g.clock
            F_low = capture_lower_bound(e0, g.Y, g.Q, g.Q, g.F, c)
            self.capture_F_bound = F_low
            if F_low is None or F_low < c.ell_m or g.x <= c.speed_ref_mps * c.capture_s:
                self.end("ABORT", f"capture entry guard failed, e0={e0:+.4f} s, F_lower={F_low}", now)
                return True
            self.capture_alpha = abs(e0)**(1.0 - c.capture_exponent) / (
                (1.0 - c.capture_exponent) * c.capture_s
            )
            self.change("CAPTURE", p.stamp, e0_s=e0, Theta0_s=g.clock, F0_m=g.F, F_lower_m=F_low)
            dt = 0.0

        if self.mode == "CAPTURE":
            if dt + 1e-9 < c.capture_s:
                self.command = capture_command(g, dt, self.capture_alpha, c)
                return True
            self.capture_Fc = g.F
            if g.F < c.ell_m:
                self.end("ABORT", f"holding entry guard failed, Fc={g.F:.4f} m", now)
                return True
            self.nominal_alignment_stamp = self.start_stamp + c.target_time_s - g.F / c.speed_ref_mps
            self.change("HOLD", p.stamp, Theta_c_s=g.clock, Fc_m=g.F,
                        nominal_alignment_time_s=self.elapsed(self.nominal_alignment_stamp))

        if self.mode == "HOLD":
            if now + 1e-9 >= self.nominal_alignment_stamp:
                self.enter_alignment(p, g, now, "nominal alignment reference reached")
            elif self.compatible(g) and g.F > 0.0:
                self.command = holding_command(g, c)
            else:
                self.enter_alignment(p, g, now, "holding state left the reserve or half-angle domain")
        elif self.mode == "ALIGN":
            x_m = self.marker_gate(p)[0]
            if x_m <= 0.0 or abs(g.psi) >= math.pi / 2.0:
                self.end("ABORT", "terminal alignment cannot approach the gate plane", now)
            else:
                a = bridge_correction(dt, c.alignment_bridge_s, self.alignment_mismatch)
                w = alignment_yaw_rate(g, c) + a.omega
                self.command = Steering(w, alignment_yaw_rate_derivative(g, w, c) + a.rate)
                if c.align_time_trim:
                    error = self.elapsed(p.stamp) + x_m / c.speed_ref_mps - c.target_time_s
                    limit = c.align_time_trim_max_fraction
                    trim = max(-limit, min(limit, c.align_time_trim_gain_per_s * error))
                    self.align_speed_fraction = smoothstep(min(1.0, dt / c.alignment_bridge_s)) * trim
        return True

    def tick(self, now):
        if self.mode == "POST_CROSS":
            if now + 1e-9 >= self.stop_due_stamp:
                self.end("DONE", "crossed_and_coasted", now)
            return
        if self.mode == "APPROACH" and now - self.phase_stamp >= self.c.approach_timeout_s:
            self.end("ABORT", "start line was not reached", now)
        if self.mode == "CAL_DRIVE":
            limit = 2.0 * self.c.calibration_distance_m / self.c.speed_cmd_feedforward_mps + 1.0
            if now - self.phase_stamp >= limit:
                self.end("ABORT", "straight calibration distance was not reached", now)
        if self.finished or self.start_stamp is None:
            return
        if self.elapsed(now) > self.c.target_time_s + self.c.late_crossing_timeout_s:
            self.end("ABORT", "gate crossing timeout", now)

    def row(self, p, now, stamp_source, fresh, odom, events):
        odom_stamp, odom_vx, odom_vy, odom_yaw_rate = odom
        cx, cy = self.kin_point(p) if p else (None, None)
        xm, ym = self.marker_gate(p) if p else (None, None)
        along, lateral = (self.start_line(p) if p and self.start_stamp is None
                          and self.c.test_mode == "gate" else (None, None))
        g = self.geometry(p, self.elapsed(p.stamp)) if p and self.start_stamp is not None else None
        sigma = wrap(g.psi - math.atan2(g.y, g.x)) if g and xm > 0 else None
        active = self.mode in ("HANDOVER", "CAPTURE", "HOLD", "ALIGN") or (
            self.mode == "ABORT" and self.crossing is None
        )
        nominal_alignment_s = (self.elapsed(self.nominal_alignment_stamp)
                               if self.nominal_alignment_stamp is not None else None)
        time_error = (self.elapsed(p.stamp) + xm / self.c.speed_ref_mps - self.c.target_time_s
                      if g and active and xm > 0.0 else None)
        return dict(
            ros_time_s=now, pose_stamp_s=p.stamp if p else None,
            t_s=self.elapsed(p.stamp) if p else None,
            t_command_s=self.elapsed(now), pose_age_s=now - p.stamp if p else None,
            pose_stamp_source=stamp_source, fresh_pose=int(fresh), phase=self.mode,
            phase_event="|".join(e["mode"] for e in events), stop_reason=self.outcome,
            marker_x_m=p.x if p else None, marker_y_m=p.y if p else None,
            yaw_deg=math.degrees(p.yaw) if p else None,
            yaw_raw_deg=math.degrees(p.measured_yaw) if p else None,
            kin_x_m=cx, kin_y_m=cy, start_along_m=along, start_cross_track_m=lateral,
            x_gate_marker_m=xm, y_gate_marker_m=ym, x_gate_kin_m=g.x if g else None,
            y_gate_kin_m=g.y if g else None, psi_deg=math.degrees(g.psi) if g else None,
            sigma_deg=math.degrees(sigma) if sigma is not None else None,
            Theta_s=g.clock if g and active else None,
            e_s=self.c.target_time_s - g.clock if g and active else None,
            F_m=g.F if g and active else None, Y_m=g.Y if g and active else None,
            Q=g.Q if g and active else None, u=self.command.u,
            u_restore=self.command.u_restore,
            omega_cmd_rad_s=self.command.omega, omega_dot_cmd_rad_s2=self.command.rate,
            speed_cmd_mps=self.speed_command, vy_cmd_mps=0.0, speed_ref_mps=self.c.speed_ref_mps,
            speed_mocap_est_mps=self.pose_speed,
            vx_odom_mps=odom_vx, vy_odom_mps=odom_vy, omega_odom_rad_s=odom_yaw_rate,
            odom_age_s=now - odom_stamp if odom_stamp is not None else None,
            target_time_s=self.c.target_time_s, event_F_lower_m=self.event_F_bound,
            capture_F_lower_m=self.capture_F_bound, Fc_m=self.capture_Fc,
            nominal_alignment_time_s=nominal_alignment_s,
            crossing_time_s=self.crossing["t_s"] if self.crossing else None,
            test_mode=self.c.test_mode, longitudinal_time_error_s=time_error,
            align_speed_trim_fraction=self.align_speed_fraction if self.c.test_mode == "gate" else None,
        )


class RosExperiment:
    def __init__(self, ros, config, pose_type, odom_type, twist_type):
        self.ros, self.c, self.Twist = ros, config, twist_type
        self.experiment = ExperimentA(config)
        self.measure_lock = threading.Lock()
        self.output_lock = threading.Lock()
        self.pose = None
        self.pose_stamp_source = None
        self.pose_rx = None
        self.odom = (None, None, None, None)
        self.output_stopped = False
        self.logged_events = 0
        self.records = 0

        folder = Path(config.log_dir).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        prefix = "CAL" if config.test_mode == "straight" else "A"
        prefix += datetime.now().strftime("_%Y%m%d_%H%M%S_%f")
        self.csv_path = folder / (prefix + ".csv")
        self.summary_path = folder / (prefix + "_summary.json")
        self.publisher = ros.Publisher(config.cmd_vel_topic, twist_type, queue_size=1)
        self.pose_sub = ros.Subscriber(config.pose_topic, pose_type, self.pose_callback, queue_size=1)
        if config.odom_topic:
            self.odom_sub = ros.Subscriber(
                config.odom_topic, odom_type, self.odom_callback, queue_size=1
            )
        ros.on_shutdown(self.stop_output)

    def pose_callback(self, msg):
        received = self.ros.get_time()
        header_stamp = msg.header.stamp.to_sec() if msg.header.stamp else 0.0
        q = msg.pose.orientation
        x, y = msg.pose.position.x, msg.pose.position.y
        nq = q.x**2 + q.y**2 + q.z**2 + q.w**2
        if not all(map(math.isfinite, (x, y, nq))) or nq <= 1e-12:
            return
        raw_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), nq - 2.0 * (q.y**2 + q.z**2))
        yaw = wrap(raw_yaw + math.radians(self.c.mocap_yaw_offset_deg))
        with self.measure_lock:
            source = self.pose_stamp_source
            if source is None:
                valid_header = header_stamp > 0.0 and -0.05 <= received - header_stamp <= 1.0
                source = "header" if valid_header else "receive_time"
            stamp = header_stamp if source == "header" else received
            if not math.isfinite(stamp) or stamp <= 0.0 or stamp - received > 0.05:
                return
            if self.pose is not None and stamp <= self.pose.stamp:
                return
            self.pose = Pose(stamp, x, y, yaw, raw_yaw)
            self.pose_stamp_source, self.pose_rx = source, received

    def odom_callback(self, msg):
        twist = msg.twist.twist
        measurement = (twist.linear.x, twist.linear.y, twist.angular.z)
        with self.measure_lock:
            self.odom = (self.ros.get_time(), *(n if math.isfinite(n) else None for n in measurement))

    def publish(self, speed, omega):
        with self.output_lock:
            if self.output_stopped:
                return
            cmd = self.Twist()
            cmd.linear.x = speed
            cmd.linear.y = 0.0
            cmd.angular.z = omega
            self.publisher.publish(cmd)

    def stop_output(self):
        with self.output_lock:
            if not self.output_stopped:
                self.output_stopped = True
                self.publisher.publish(self.Twist())

    def save_summary(self):
        e = self.experiment
        nominal_alignment_s = (e.elapsed(e.nominal_alignment_stamp)
                               if e.nominal_alignment_stamp is not None else None)
        summary = dict(
            configuration=asdict(self.c), outcome=e.outcome, exit_mode=e.exit_mode,
            csv_file=str(self.csv_path), start_stamp_s=e.start_stamp,
            preroll=e.preroll, calibration=e.calibration,
            crossing=e.crossing, stop_stamp_s=e.stop_stamp,
            stop_time_s=e.elapsed(e.stop_stamp) if e.stop_stamp is not None else None,
            post_crossing_duration_s=(e.stop_stamp - e.crossing["stamp"]
                                      if e.stop_stamp is not None and e.crossing else None),
            stop_due_stamp_s=e.stop_due_stamp,
            peak_abs_omega_cmd_rad_s=e.peak_omega, Fc_m=e.capture_Fc,
            nominal_alignment_time_s=nominal_alignment_s,
            events=e.events,
        )
        self.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8")

    def run(self):
        ros, e, c = self.ros, self.experiment, self.c
        rate = ros.Rate(c.loop_hz)
        started = ros.get_time()
        ros.loginfo("MEC A 040 [%s, %s]: pose=%s cmd_vel=%s, lateral command=0",
                    c.car_name, c.test_mode, c.pose_topic, c.cmd_vel_topic)
        if c.test_mode == "straight":
            ros.loginfo("MEC straight: known chassis heading %.2f deg, distance %.2f m, speed cmd %.4f m/s",
                        c.calibration_heading_deg, c.calibration_distance_m, c.speed_cmd_feedforward_mps)
        else:
            raw_start = math.degrees(wrap(e.start_yaw - math.radians(c.mocap_yaw_offset_deg)))
            ros.loginfo("A: marker staging near (%.3f, %.3f) m, heading %.1f deg (raw NOKOV %.1f deg)",
                        c.start_marker_x_m - c.nominal_preroll_m * e.start_h[0],
                        c.start_marker_y_m - c.nominal_preroll_m * e.start_h[1],
                        c.start_heading_deg, raw_start)
            ros.loginfo("A: gate center (%.3f, %.3f) m, heading %.1f deg, target time %.2f s",
                        c.target_marker_x_m, c.target_marker_y_m, c.target_heading_deg, c.target_time_s)
            ros.loginfo("A calibration: yaw offset %+.2f deg, marker offset %.3f m, "
                        "speed cmd %.4f m/s, reference %.3f m/s",
                        c.mocap_yaw_offset_deg, c.kinematic_offset_m,
                        c.speed_cmd_feedforward_mps, c.speed_ref_mps)
            ros.loginfo("A terminal: ALIGN to the gate, time trim %s, zero yaw for %.2f s after crossing",
                        "enabled" if c.align_time_trim else "disabled", c.coast_after_crossing_s)
            ros.loginfo("A terminal: ALIGN course offset %+.2f deg", c.align_course_offset_deg)
        ros.loginfo("CSV: %s | summary: %s", self.csv_path, self.summary_path)
        header = tuple(e.row(None, started, None, False, self.odom, ()))
        try:
            with self.csv_path.open("x", newline="", encoding="utf-8") as output:
                rows = csv.DictWriter(output, fieldnames=header)
                rows.writeheader()
                while not ros.is_shutdown() and not e.finished:
                    with self.measure_lock:
                        pose, source, rx, odom = self.pose, self.pose_stamp_source, self.pose_rx, self.odom
                    now = ros.get_time()
                    fresh = False
                    previous_preroll = e.preroll
                    if pose is None:
                        if now - started >= c.first_pose_timeout_s:
                            e.end("ABORT", "no valid NOKOV pose received", now)
                    elif max(now - pose.stamp, now - rx) > c.pose_watchdog_s:
                        e.end("ABORT", "NOKOV pose watchdog", now)
                    else:
                        fresh = e.process_pose(pose, now)
                        e.tick(now)
                    if e.preroll is not None and previous_preroll is None:
                        ros.loginfo("A preroll: %s", e.preroll)

                    if not all(map(math.isfinite, (e.command.omega, e.command.rate))):
                        e.end("ABORT", "non-finite angular command", now)
                    self.publish(e.speed_command, e.command.omega)
                    if e.start_stamp is not None:
                        e.peak_omega = max(e.peak_omega, abs(e.command.omega))
                    events = e.events[self.logged_events:]
                    for event in events:
                        ros.loginfo("A %s at t=%s %s", event["mode"], event["t_s"],
                                    event.get("reason", ""))
                        if event["mode"] == "POST_CROSS":
                            ros.loginfo("A gate errors: time %+.4f s, lateral %+.4f m, heading %+.2f deg",
                                        event["time_error_s"], event["lateral_error_m"],
                                        event["heading_error_deg"])
                        if event["mode"] == "DONE" and e.calibration is not None:
                            data = e.calibration
                            ros.loginfo("MEC calibration: course minus body %+.2f deg, steady speed %.4f m/s",
                                        data["course_minus_body_deg"], data["steady_speed_mps"])
                            ros.loginfo("MEC calibration: _mocap_yaw_offset_deg:=%.3f "
                                        "_speed_cmd_feedforward_mps:=%.4f",
                                        data["mocap_yaw_offset_deg"], data["suggested_speed_cmd_mps"])
                    self.logged_events = len(e.events)
                    if fresh or events:
                        rows.writerow(e.row(pose, now, source, fresh, odom, events))
                        self.records += 1
                        if events or self.records % 25 == 0:
                            output.flush()
                    if not e.finished:
                        rate.sleep()
        except ros.ROSInterruptException:
            pass
        except Exception as exc:
            e.end("ABORT", "exception: " + str(exc), ros.get_time())
            raise
        finally:
            if not e.finished:
                e.end("ABORT", "node shutdown", ros.get_time())
            try:
                self.stop_output()
            finally:
                self.save_summary()
            ros.loginfo("MEC %s | CSV: %s | summary: %s", e.outcome, self.csv_path, self.summary_path)
            time.sleep(0.06)


def main():
    import rospy
    from geometry_msgs.msg import PoseStamped, Twist

    rospy.init_node("mec_gate_A_040", anonymous=True)
    config = Config.from_ros(rospy)
    odom_type = None
    if config.odom_topic:
        from nav_msgs.msg import Odometry
        odom_type = Odometry
    RosExperiment(rospy, config, PoseStamped, odom_type, Twist).run()


if __name__ == "__main__":
    main()

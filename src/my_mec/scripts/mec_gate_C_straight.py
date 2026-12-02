#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""麦克纳姆底盘的 TCST C 组直行入场实验。

ROS 1，默认车名 car6。只发布 linear.x 和 angular.z，linear.y 恒为零。
手摆动捕标记点于 (-2.000, -1.700) m，车头沿世界坐标 56 度。
向前直行 0.44 m 穿越起跑线后计时，过线前角速率指令为零。
速度参考 0.175 m/s，速度指令恒为 0.17675 m/s，目标时间 27.170 s。
过线后执行短脚本、几何调整、门场接入、捕获及保持至闭环过门。
过门后用零角速度续行 1 s，停车并在终端输出运行结果。

用法  python3 mec_gate_C_straight.py _car_name:=car6
CSV 和 JSON 摘要写入 ~/tcst_mec_c_logs/。支持 ROS 私有参数覆盖 Config。
门坐标 Q 带符号，未进入相容分支时 F 留空。_odom_topic 可选，仅用于记录。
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
    log_dir: str = "~/tcst_mec_c_logs"
    loop_hz: float = 50.0
    pose_watchdog_s: float = 0.10
    first_pose_timeout_s: float = 8.0
    approach_timeout_s: float = 11.0
    late_crossing_timeout_s: float = 0.70

    staging_marker_x_m: float = -2.000
    staging_marker_y_m: float = -1.700
    start_heading_deg: float = 56.0
    nominal_preroll_m: float = 0.44
    staging_lateral_tol_m: float = 0.060
    staging_heading_tol_deg: float = 6.0
    start_lateral_tol_m: float = 0.090
    start_heading_tol_deg: float = 6.0

    target_marker_x_m: float = 2.44
    target_marker_y_m: float = -0.23
    target_heading_deg: float = -2.0
    target_time_s: float = 27.170
    crossing_time_tolerance_s: float = 0.20
    crossing_heading_tolerance_deg: float = 2.0
    speed_ref_mps: float = 0.175
    speed_cmd_feedforward_mps: float = 0.17675
    mocap_yaw_offset_deg: float = 0.0
    kinematic_offset_m: float = 0.0

    k: float = 1.68
    ell_m: float = 0.30
    task_duration_s: float = 4.62
    task_ramp_s: float = 0.48
    task_yaw_rate_rad_s: float = -0.43
    task_taper_s: float = 2.03
    task_tail_s: float = 0.66
    task_exit_yaw_rate_rad_s: float = -0.015
    geometry_turn_s: float = 6.14
    geometry_heading_deg: float = 60.0
    geometry_ramp_s: float = 0.90
    capture_s: float = 1.30
    capture_exponent: float = 0.61
    hold_gain: float = 0.625
    smooth_y_m: float = 0.20
    smooth_q: float = 0.15
    resource_scale_m: float = 1.0
    hold_resource_target_m: float = 0.65
    hold_resource_gain_per_s: float = 1.875
    min_gate_y_m: float = 0.032
    alignment_rate_per_s: float = 0.72

    alignment_bridge_s: float = 0.256
    coast_after_crossing_s: float = 1.0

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
        config = cls(car_name=car_name, **parameters)
        config.validate()
        return config

    def validate(self):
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
            self.start_heading_tol_deg, self.crossing_time_tolerance_s,
            self.crossing_heading_tolerance_deg, self.speed_ref_mps,
            self.speed_cmd_feedforward_mps, self.ell_m, self.geometry_turn_s,
            self.geometry_ramp_s, self.capture_s, self.hold_gain, self.smooth_y_m, self.smooth_q,
            self.resource_scale_m, self.hold_resource_gain_per_s,
            self.min_gate_y_m, self.alignment_rate_per_s, self.alignment_bridge_s,
            self.coast_after_crossing_s,
        )
        if min(positive) <= 0 or self.kinematic_offset_m < 0:
            raise ValueError("Durations, speed and margins must be positive")
        if self.hold_resource_target_m <= self.ell_m:
            raise ValueError("The holding reserve target must exceed ell")
        if not 5.0 / 3.0 < self.k < 2.0 or not 0.5 < self.capture_exponent < 1.0:
            raise ValueError("Require 5/3 < k < 2 and 1/2 < capture exponent < 1")
        if (self.task_ramp_s <= 0.0 or self.task_taper_s <= 0.0 or self.task_tail_s < 0.0
                or self.task_ramp_s + self.task_taper_s + self.task_tail_s >= self.task_duration_s):
            raise ValueError("The task duration must fit the ramp, plateau, taper and tail")
        if not 0.0 < self.geometry_heading_deg < 90.0:
            raise ValueError("The geometry heading magnitude must be between 0 and 90 deg")
        active_time = self.task_duration_s + self.geometry_turn_s + self.geometry_ramp_s + self.capture_s
        if self.target_time_s <= active_time:
            raise ValueError("The target time must leave time for passage after capture")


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


def scripted_steering(elapsed, c):
    """Start at zero, hold the scripted rate, and taper to the handover rate."""
    w = c.task_yaw_rate_rad_s
    if elapsed < c.task_ramp_s:
        r = max(0.0, elapsed / c.task_ramp_s)
        return Steering(w * smoothstep(r), w * smoothstep_prime(r) / c.task_ramp_s)
    taper_start = c.task_duration_s - c.task_taper_s - c.task_tail_s
    if elapsed < taper_start:
        return Steering(w)
    r = min(1.0, (elapsed - taper_start) / c.task_taper_s)
    dw = c.task_exit_yaw_rate_rad_s - w
    return Steering(w + dw * smoothstep(r), dw * smoothstep_prime(r) / c.task_taper_s)


def gate_rate(g, c):
    return -c.speed_ref_mps * (c.k - 1.0) * math.sin(g.psi)**2 / g.y


def gate_rate_derivative(g, c, omega):
    v = c.speed_ref_mps
    return -v * (c.k - 1.0) * (
        math.sin(2.0 * g.psi) * omega / g.y + v * math.sin(g.psi)**3 / g.y**2
    )


def resource_coefficient(Q, c):
    return 0.5 * c.speed_ref_mps * (1.0 + c.k / ((2.0 - c.k) * Q**2))


def capture_lower_bound(e, Y, q_low, q_high, F, c, duration):
    """Sufficient bound F_c, also usable for a conservative entry enclosure."""
    v, tau, k = c.speed_ref_mps, duration, c.k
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


def turn_polynomial(r, duration, entry):
    """The inherited steering contributes h, dh/dt and d²h/dt²."""
    j = 0.5 * r**2 * (1.0 - r)**3
    jp = 0.5 * r * (1.0 - r)**2 * (2.0 - 5.0 * r)
    jpp = 1.0 - 9.0 * r + 18.0 * r**2 - 10.0 * r**3
    p_second = -36.0 * r + 96.0 * r**2 - 60.0 * r**3
    h = duration * entry.omega * transition_poly(r) + duration**2 * entry.rate * j
    h_dot = entry.omega * transition_poly_prime(r) + duration * entry.rate * jp
    h_ddot = entry.omega * p_second / duration + entry.rate * jpp
    return h, h_dot, h_ddot


def geometry_turn(g, elapsed, duration, target, initial_error, entry):
    # On the nominal model e(t) = e(0) * (1 - r**4)**2.5.
    r = min(1.0, max(0.0, elapsed / duration))
    h, h_dot, h_ddot = turn_polynomial(r, duration, entry)
    e = target - g.psi + h
    alpha = 10.0 * abs(initial_error)**0.4 / duration
    gain = alpha * r**3
    gain_dot = 3.0 * alpha * r**2 / duration
    signed_error = math.copysign(abs(e)**0.6, e)
    w = h_dot + gain * signed_error
    wd = h_ddot + gain_dot * signed_error - 0.6 * gain**2 * math.copysign(abs(e)**0.2, e)
    return Steering(w, wd)


def geometry_endpoint(g, duration, target, side, entry, v):
    # Composite midpoint integration of the nominal heading. The error bound
    # uses the second derivative bound for sin(psi(r)) and cos(psi(r)).
    count = 64
    dpsi = target - g.psi
    sin_sum = cos_sum = 0.0
    for idx in range(count):
        r = (idx + 0.5) / count
        h, _, _ = turn_polynomial(r, duration, entry)
        heading = target + h - dpsi * (1.0 - r**4)**2.5
        sin_sum += math.sin(heading)
        cos_sum += math.cos(heading)
    peak_shape_slope = 10.0 * (1.0 / 3.0)**0.75 * (2.0 / 3.0)**1.5
    L1 = peak_shape_slope * abs(dpsi) + duration * abs(entry.omega) + 1.5 * duration**2 * abs(entry.rate)
    L2 = 60.0 * abs(dpsi) + 9.0 * duration * abs(entry.omega) + 3.0 * duration**2 * abs(entry.rate)
    E = v * duration * (L1**2 + L2) / (24.0 * count**2)
    return g.x - v * duration * cos_sum / count, side * (g.y - v * duration * sin_sum / count), E


def geometry_ramp(g, elapsed, c, entry):
    r = min(1.0, max(0.0, elapsed / c.geometry_ramp_s))
    field = gate_rate(g, c)
    weight = smoothstep(r)
    # The nominal turn ends at (0, 0). A sampled turn can leave a nonzero
    # command. Reuse the steering bridge to match it at the ramp entry.
    correction = bridge_correction(elapsed, c.geometry_ramp_s, entry)
    w = weight * field + correction.omega
    wd = (smoothstep_prime(r) * field / c.geometry_ramp_s
          + weight * gate_rate_derivative(g, c, w) + correction.rate)
    return Steering(w, wd)


def clock_steering(g, u, c):
    gain = c.k * c.speed_ref_mps * (1.0 + math.cos(g.psi)) / g.y
    return gate_rate(g, c) + gain * u, gain


def steering_derivative(g, w, gain, u, u_dot, c):
    v = c.speed_ref_mps
    gain_dot = c.k * v * (
        -math.sin(g.psi) * w / g.y + (1.0 + math.cos(g.psi)) * v * math.sin(g.psi) / g.y**2
    )
    return gate_rate_derivative(g, c, w) + gain_dot * u + gain * u_dot


def capture_command(g, elapsed, alpha, c, duration):
    r = min(1.0, max(0.0, elapsed / duration))
    e = c.target_time_s - g.clock
    b = c.capture_exponent
    e_signed = math.copysign(abs(e)**b, e)
    a = alpha * smoothstep_prime(r)
    u = a * e_signed
    u_dot = alpha * smoothstep_second(r) * e_signed / duration - (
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
    return rate**2 / c.speed_ref_mps * g.y - 2.0 * rate * g.psi


class ExperimentC:
    """Pose-synchronous controller. Only the ROS wrapper sends commands."""

    def __init__(self, config):
        config.validate()
        self.c = config
        self.start_h = direction(config.start_heading_deg)
        self.start_center = (
            config.staging_marker_x_m + config.nominal_preroll_m * self.start_h[0],
            config.staging_marker_y_m + config.nominal_preroll_m * self.start_h[1],
        )
        self.goal_h = direction(config.target_heading_deg)
        self.start_yaw = math.radians(config.start_heading_deg)
        self.goal_yaw = math.radians(config.target_heading_deg)
        self.goal_cx = config.target_marker_x_m - config.kinematic_offset_m * self.goal_h[0]
        self.goal_cy = config.target_marker_y_m - config.kinematic_offset_m * self.goal_h[1]
        self.mode = "WAIT_POSE"
        self.phase_stamp = None
        self.start_stamp = None
        self.start_pose = None
        self.nominal_alignment_stamp = None
        self.stop_stamp = None
        self.stop_from_mode = None
        self.stop_due_stamp = None
        self.previous = None
        self.pose_speed = None
        self.approach_samples = deque(maxlen=max(4, math.ceil(0.4 * config.loop_hz) + 2))
        self.preroll = None
        self.command = Steering()
        self.turn_entry = Steering()
        self.turn_target = None
        self.turn_error = None
        self.geometry_side = None
        self.ramp_entry = Steering()
        self.alignment_mismatch = Steering()
        self.capture_alpha = 0.0
        self.crossing = None
        self.events = []
        self.outcome = None
        self.exit_mode = None
        self.peak_omega = 0.0
        self.capture_F_bound = None
        self.capture_Fc = None

    @property
    def finished(self):
        return self.mode in ("DONE", "ABORT")

    @property
    def speed_command(self):
        return 0.0 if self.mode in ("WAIT_POSE", "DONE", "ABORT") else self.c.speed_cmd_feedforward_mps

    def elapsed(self, stamp):
        return None if self.start_stamp is None else stamp - self.start_stamp

    def change(self, mode, stamp, **details):
        self.mode, self.phase_stamp = mode, stamp
        self.events.append(dict(mode=mode, stamp=stamp, t_s=self.elapsed(stamp), **details))

    def end(self, mode, reason, now, **details):
        if not self.finished:
            self.command = Steering()
            self.outcome, self.stop_stamp = reason, now
            self.stop_from_mode = self.mode
            self.change(mode, now, from_mode=self.stop_from_mode, reason=reason, **details)

    def marker_gate(self, p):
        return project(self.c.target_marker_x_m - p.x, self.c.target_marker_y_m - p.y, self.goal_h)

    def start_line(self, p):
        x, y = self.start_center
        return project(p.x - x, p.y - y, self.start_h)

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

        times = [p.stamp - at_line.stamp for p in poses]
        mean_t = sum(times) / len(times)
        centered = [t - mean_t for t in times]
        spread = sum(t**2 for t in centered)
        points = [self.kin_point(p) for p in poses]
        vx = sum(t * x for t, (x, _) in zip(centered, points)) / spread
        vy = sum(t * y for t, (_, y) in zip(centered, points)) / spread
        speed = math.hypot(vx, vy)
        result["preroll_speed_mps"] = speed
        if speed > 0.05:
            course = math.atan2(vy, vx)
            raw = at_line.measured_yaw
            mean_raw = raw + sum(wrap(p.measured_yaw - raw) for p in poses) / len(poses)
            result.update(preroll_motion_heading_deg=math.degrees(course),
                          preroll_estimated_yaw_offset_deg=math.degrees(wrap(course - mean_raw)))
        return result

    def activate(self, at_line, now):
        c = self.c
        self.start_pose = at_line
        self.preroll = self.preroll_diagnostics(at_line)
        e_y = self.preroll["start_lateral_error_m"]
        e_psi = self.preroll["start_yaw_error_deg"]
        if abs(e_y) > c.start_lateral_tol_m or abs(e_psi) > c.start_heading_tol_deg:
            self.end("ABORT", f"start-line mismatch y={e_y:+.3f} m yaw={e_psi:+.2f} deg",
                     now, **self.preroll)
            return
        self.start_stamp = at_line.stamp
        g = self.geometry(at_line, 0.0)
        self.change("TASK", at_line.stamp, reason="start line crossed",
                    theta_s=g.clock, y_kin_m=g.y, psi_deg=math.degrees(g.psi),
                    task_duration_s=c.task_duration_s, task_yaw_rate_rad_s=c.task_yaw_rate_rad_s)

    def begin_geometry(self, p, g, now):
        c = self.c
        details = dict(x_kin_m=g.x, y_kin_m=g.y, psi_deg=math.degrees(g.psi),
                       Q=g.Q, direct_branch_ok=self.compatible(g),
                       omega_in_rad_s=self.command.omega, omega_dot_in_rad_s2=self.command.rate)
        if g.Q >= 0.0:
            self.end("ABORT", "C case requires an outward heading at task exit", now, **details)
            return
        clearance = g.x - c.speed_ref_mps * (c.geometry_turn_s + c.geometry_ramp_s + c.capture_s)
        if clearance <= 0.0 or g.Y < c.min_gate_y_m or abs(g.psi) >= math.pi / 2.0:
            self.end("ABORT", "geometry entry distance or chart guard", now, **details)
            return
        self.geometry_side = math.copysign(1.0, g.y)
        self.turn_entry = self.command
        self.turn_target = self.geometry_side * math.radians(c.geometry_heading_deg)
        self.turn_error = self.turn_target - g.psi
        x_g, z_g, error = geometry_endpoint(
            g, c.geometry_turn_s, self.turn_target, self.geometry_side, self.turn_entry, c.speed_ref_mps
        )
        q_g = math.tan(abs(self.turn_target) / 2.0)
        Y_lower = z_g - error - c.speed_ref_mps * c.geometry_ramp_s * 2.0 * q_g / (1.0 + q_g**2)
        details.update(geometry_side=self.geometry_side, psi_goal_deg=math.degrees(self.turn_target),
                       x_g_nominal_m=x_g, Z_g_nominal_m=z_g, geometry_position_bound_m=error,
                       Y0_nominal_lower_m=Y_lower, approach_clearance_m=clearance)
        if Y_lower <= 0.0:
            self.end("ABORT", "nominal geometry ramp would leave the chosen side", now, **details)
            return
        self.change("GEOMETRY_TURN", p.stamp, reason="outward heading at task exit", **details)

    def begin_ramp(self, p, g, now):
        c = self.c
        details = dict(x_kin_m=g.x, y_kin_m=g.y, psi_deg=math.degrees(g.psi),
                       psi_goal_deg=math.degrees(self.turn_target), Z_g_m=self.geometry_side * g.y,
                       Q=g.Q, Theta_s=g.clock, F_m=g.F, omega_in_rad_s=self.command.omega,
                       omega_dot_in_rad_s2=self.command.rate)
        if not self.compatible(g) or details["Z_g_m"] <= 0.0 or g.Q >= 1.0:
            self.end("ABORT", "turn completed outside the compatible ramp domain", now, **details)
            return
        Y_lower = g.Y - c.speed_ref_mps * c.geometry_ramp_s
        details["ramp_Y_lower_m"] = Y_lower
        if Y_lower <= 0.0:
            self.end("ABORT", "insufficient lateral distance for the gate ramp", now, **details)
            return
        self.ramp_entry = self.command
        self.change("GATE_RAMP", p.stamp, reason="measured compatible turn endpoint", **details)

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
                self.command = Steering()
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
        if self.mode == "TASK":
            if dt + 1e-9 < c.task_duration_s:
                self.command = scripted_steering(dt, c)
                return True
            self.begin_geometry(p, g, now)
            if self.finished:
                return True
            dt = 0.0

        if self.mode == "GEOMETRY_TURN":
            if dt + 1e-9 < c.geometry_turn_s:
                self.command = geometry_turn(
                    g, dt, c.geometry_turn_s, self.turn_target, self.turn_error, self.turn_entry
                )
                return True
            self.begin_ramp(p, g, now)
            if self.finished:
                return True
            dt = 0.0

        if self.mode in ("GATE_RAMP", "CAPTURE"):
            if not self.compatible(g) or self.geometry_side * g.y <= 0.0:
                self.end("ABORT", "incompatible gate state during ramp or capture", now)
                return True
        if self.mode == "GATE_RAMP":
            if dt + 1e-9 < c.geometry_ramp_s:
                self.command = geometry_ramp(g, dt, c, self.ramp_entry)
                return True
            e0 = c.target_time_s - g.clock
            F_low = capture_lower_bound(e0, g.Y, g.Q, g.Q, g.F, c, c.capture_s)
            self.capture_F_bound = F_low
            details = dict(e0_s=e0, Theta0_s=g.clock, F0_m=g.F, F_lower_m=F_low,
                           x_kin_m=g.x, Y_m=g.Y, Q=g.Q, capture_duration_s=c.capture_s)
            if (F_low is None or not math.isfinite(F_low) or F_low < c.ell_m
                    or g.x <= c.speed_ref_mps * c.capture_s):
                self.end("ABORT", f"capture entry guard failed, e0={e0:+.4f} s, F_lower={F_low}",
                         now, **details)
                return True
            self.capture_alpha = abs(e0)**(1.0 - c.capture_exponent) / (
                (1.0 - c.capture_exponent) * c.capture_s
            )
            self.change("CAPTURE", p.stamp, reason="measured capture entry passed", **details)
            dt = 0.0

        if self.mode == "CAPTURE":
            if dt + 1e-9 < c.capture_s:
                self.command = capture_command(g, dt, self.capture_alpha, c, c.capture_s)
                return True
            self.capture_Fc = g.F
            if g.F < c.ell_m:
                self.end("ABORT", f"holding entry guard failed, Fc={g.F:.4f} m", now,
                         Fc_m=g.F, Theta_c_s=g.clock)
                return True
            self.nominal_alignment_stamp = self.start_stamp + c.target_time_s - g.F / c.speed_ref_mps
            self.change("HOLD", p.stamp, Theta_c_s=g.clock, Fc_m=g.F,
                        nominal_alignment_time_s=self.elapsed(self.nominal_alignment_stamp))

        if self.mode == "HOLD":
            if now + 1e-9 >= self.nominal_alignment_stamp:
                self.enter_alignment(p, g, now, "nominal alignment time reached")
            elif self.compatible(g) and g.F > 0.0:
                self.command = holding_command(g, c)
            else:
                self.enter_alignment(p, g, now, "holding state left the reserve or half-angle domain")
        elif self.mode == "ALIGN":
            if self.marker_gate(p)[0] <= 0.0 or abs(g.psi) >= math.pi / 2.0:
                self.end("ABORT", "terminal alignment cannot approach the gate plane", now)
            else:
                a = bridge_correction(dt, c.alignment_bridge_s, self.alignment_mismatch)
                w = alignment_yaw_rate(g, c) + a.omega
                self.command = Steering(w, alignment_yaw_rate_derivative(g, w, c) + a.rate)
        return True

    def tick(self, now):
        if self.mode == "POST_CROSS":
            if now + 1e-9 >= self.stop_due_stamp:
                self.end("DONE", "crossed_and_coasted", now)
            return
        if self.mode == "APPROACH" and now - self.phase_stamp >= self.c.approach_timeout_s:
            self.end("ABORT", "start line was not reached", now)
        if self.finished or self.start_stamp is None:
            return
        if self.elapsed(now) > self.c.target_time_s + self.c.late_crossing_timeout_s:
            self.end("ABORT", "gate crossing timeout", now)

    def row(self, p, now, stamp_source, fresh, odom, events):
        odom_stamp, odom_vx, odom_vy, odom_yaw_rate = odom
        cx, cy = self.kin_point(p) if p else (None, None)
        xm, ym = self.marker_gate(p) if p else (None, None)
        along, lateral = self.start_line(p) if p and self.start_stamp is None else (None, None)
        g = self.geometry(p, self.elapsed(p.stamp)) if p and self.start_stamp is not None else None
        sigma = wrap(g.psi - math.atan2(g.y, g.x)) if g and xm > 0 else None
        active = self.mode in ("TASK", "GEOMETRY_TURN", "GATE_RAMP", "CAPTURE", "HOLD", "ALIGN") or (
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
            capture_duration_s=self.c.capture_s, geometry_side=self.geometry_side,
            phase_elapsed_s=p.stamp - self.phase_stamp if p and self.phase_stamp is not None else None,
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
            target_time_s=self.c.target_time_s,
            capture_F_lower_m=self.capture_F_bound, Fc_m=self.capture_Fc,
            nominal_alignment_time_s=nominal_alignment_s,
            longitudinal_time_error_s=time_error,
            crossing_time_s=self.crossing["t_s"] if self.crossing else None,
        )


class RosExperiment:
    def __init__(self, ros, config, pose_type, odom_type, twist_type):
        self.ros, self.c, self.Twist = ros, config, twist_type
        self.experiment = ExperimentC(config)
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
        prefix = datetime.now().strftime("C_%Y%m%d_%H%M%S_%f")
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

    def run_summary(self):
        e, c = self.experiment, self.c
        crossing = e.crossing
        time_ok = heading_ok = None
        if crossing is not None:
            time_ok = abs(crossing["time_error_s"]) <= c.crossing_time_tolerance_s
            heading_ok = abs(crossing["heading_error_deg"]) <= c.crossing_heading_tolerance_deg
        if e.mode == "ABORT":
            result = "ABORT"
        elif time_ok and heading_ok:
            result = "PASS"
        else:
            result = "OUT_OF_TOLERANCE"
        nominal_alignment_s = (e.elapsed(e.nominal_alignment_stamp)
                               if e.nominal_alignment_stamp is not None else None)
        return dict(
            scenario="C_straight_entry", result=result,
            configuration=asdict(c), outcome=e.outcome, exit_mode=e.exit_mode,
            stopped_from=e.stop_from_mode, phase_at_stop=e.mode,
            csv_file=str(self.csv_path), start_stamp_s=e.start_stamp,
            start_line_point_m=e.start_center,
            start_line_pose=asdict(e.start_pose) if e.start_pose is not None else None,
            preroll=e.preroll, crossing=crossing, gate_crossed=crossing is not None,
            crossing_time_within_tolerance=time_ok, crossing_heading_within_tolerance=heading_ok,
            stop_stamp_s=e.stop_stamp,
            stop_time_s=e.elapsed(e.stop_stamp) if e.stop_stamp is not None else None,
            post_crossing_duration_s=(e.stop_stamp - crossing["stamp"]
                                      if e.stop_stamp is not None and crossing is not None else None),
            stop_due_stamp_s=e.stop_due_stamp,
            peak_abs_omega_cmd_rad_s=e.peak_omega, Fc_m=e.capture_Fc,
            capture_F_lower_m=e.capture_F_bound,
            nominal_alignment_time_s=nominal_alignment_s,
            phase_times_s={event["mode"]: event["t_s"] for event in e.events if event["t_s"] is not None},
            events=e.events,
        )

    def report_summary(self, summary):
        c, e = self.c, self.experiment
        result = summary["result"]
        lines = [f"C RESULT {result} | stopped from {e.stop_from_mode} | {e.outcome}"]
        if e.start_pose is not None:
            start = e.start_pose
            speed = e.preroll.get("preroll_speed_mps")
            speed_text = f"{speed:.3f} m/s" if speed is not None else "--"
            lines.append(f"C ENTRY ({start.x:.3f}, {start.y:.3f}) m | yaw {math.degrees(start.yaw):.2f} deg"
                         f" | measured straight speed {speed_text}")
        crossing = summary["crossing"]
        if crossing is None:
            lines.append(f"C GATE not crossed | target T {c.target_time_s:.3f} s")
        else:
            time_status = "PASS" if summary["crossing_time_within_tolerance"] else "FAIL"
            yaw_status = "PASS" if summary["crossing_heading_within_tolerance"] else "FAIL"
            lines.append(f"C GATE crossed from {crossing['from_mode']} | T {crossing['t_s']:.4f} s"
                         f" | target {c.target_time_s:.3f} s"
                         f" | time error {crossing['time_error_s']:+.4f} s"
                         f" [{time_status}, tolerance {c.crossing_time_tolerance_s:.2f} s]")
            lines.append(f"C ERRORS gate lateral {crossing['lateral_error_m']:+.4f} m"
                         f" | heading {crossing['heading_error_deg']:+.2f} deg"
                         f" [{yaw_status}, tolerance {c.crossing_heading_tolerance_deg:.1f} deg]")
        if summary["phase_times_s"]:
            phases = (f"{mode}={elapsed:.3f}" for mode, elapsed in summary["phase_times_s"].items())
            lines.append("C PHASE TIMES from start line (s) | " + " | ".join(phases))
        floor, fc = e.capture_F_bound, e.capture_Fc
        floor_text = f"{floor:.3f} m" if floor is not None else "--"
        fc_text = f"{fc:.3f} m" if fc is not None else "--"
        lines.append(f"C CAPTURE F_lower {floor_text} | Fc {fc_text} | ell {c.ell_m:.3f} m"
                     f" | peak |omega_cmd| {e.peak_omega:.3f} rad/s")
        lines.append(f"C CSV {self.csv_path}")
        try:
            self.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
        except OSError as exc:
            self.ros.logerr("C JSON write failed for %s (%s)", self.summary_path, exc)
        else:
            lines.append(f"C JSON {self.summary_path}")
        log = self.ros.loginfo if result == "PASS" else self.ros.logwarn
        log("\n%s", "\n".join(lines))

    def run(self):
        ros, e, c = self.ros, self.experiment, self.c
        rate = ros.Rate(c.loop_hz)
        started = ros.get_time()
        raw_start = math.degrees(wrap(e.start_yaw - math.radians(c.mocap_yaw_offset_deg)))
        ros.loginfo("MEC C [%s] pose=%s cmd_vel=%s, linear.y=0",
                    c.car_name, c.pose_topic, c.cmd_vel_topic)
        ros.loginfo("C marker staging (%.3f, %.3f) m, raw NOKOV heading %.1f deg",
                    c.staging_marker_x_m, c.staging_marker_y_m, raw_start)
        ros.loginfo("C start line (%.3f, %.3f) m, gate (%.3f, %.3f) m, heading %.1f deg, T=%.3f s",
                    *e.start_center, c.target_marker_x_m, c.target_marker_y_m,
                    c.target_heading_deg, c.target_time_s)
        ros.loginfo("C straight entry %.2f m with omega=0 | fixed speed cmd %.5f m/s, reference %.3f m/s",
                    c.nominal_preroll_m, c.speed_cmd_feedforward_mps, c.speed_ref_mps)
        ros.loginfo("C task %.2f s, yaw rate %+.3f rad/s, tapered to %+.3f rad/s at handover",
                    c.task_duration_s, c.task_yaw_rate_rad_s, c.task_exit_yaw_rate_rad_s)
        ros.loginfo("C geometry heading magnitude %.1f deg, turn %.2f s, ramp %.2f s, capture %.2f s",
                    c.geometry_heading_deg, c.geometry_turn_s, c.geometry_ramp_s, c.capture_s)
        ros.loginfo("C CSV %s | summary %s", self.csv_path, self.summary_path)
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
                        ros.loginfo("C preroll %s", e.preroll)

                    if not all(map(math.isfinite, (e.command.omega, e.command.rate))):
                        e.end("ABORT", "non-finite angular command", now)
                    self.publish(e.speed_command, e.command.omega)
                    if e.start_stamp is not None:
                        e.peak_omega = max(e.peak_omega, abs(e.command.omega))
                    events = e.events[self.logged_events:]
                    for event in events:
                        ros.loginfo("C %s at t=%s %s", event["mode"], event["t_s"], event.get("reason", ""))
                        if event["mode"] == "GEOMETRY_TURN":
                            ros.loginfo("C entry y=%+.3f m psi=%+.2f deg Q=%+.4f omega_e=%+.3f rad/s",
                                        event["y_kin_m"], event["psi_deg"], event["Q"], event["omega_in_rad_s"])
                        if event["mode"] == "GATE_RAMP":
                            ros.loginfo("C turn endpoint Z_g=%.3f m psi_g=%+.2f deg Q_g=%.4f",
                                        event["Z_g_m"], event["psi_deg"], event["Q"])
                        if event["mode"] == "CAPTURE":
                            ros.loginfo("C t0 Theta=%.4f s F0=%.3f m F_lower=%.3f m",
                                        event["Theta0_s"], event["F0_m"], event["F_lower_m"])
                        if event["mode"] == "HOLD":
                            ros.loginfo("C capture end Theta_c=%.4f s Fc=%.3f m",
                                        event["Theta_c_s"], event["Fc_m"])
                        if event["mode"] == "POST_CROSS":
                            ros.loginfo("C gate errors time %+.4f s, lateral %+.4f m, heading %+.2f deg",
                                        event["time_error_s"], event["lateral_error_m"], event["heading_error_deg"])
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
                self.report_summary(self.run_summary())
                time.sleep(0.06)


def main():
    import rospy
    from geometry_msgs.msg import PoseStamped, Twist

    rospy.init_node("mec_gate_C_straight", anonymous=True)
    config = Config.from_ros(rospy)
    odom_type = None
    if config.odom_topic:
        from nav_msgs.msg import Odometry
        odom_type = Odometry
    RosExperiment(rospy, config, PoseStamped, odom_type, Twist).run()


if __name__ == "__main__":
    main()

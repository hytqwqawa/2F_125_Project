#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TCST B 组，固定角速度模拟中途任务的 ROS 1 实车过门实验。

在已启动动捕和底盘驱动的 ROS 环境中运行 rosrun my_ackermann tcst_gate_B.py。
把 NOKOV 标记点摆在约 (-2.048, -1.694) m，车头指向起跑点，世界系航向为 76°。
动捕航向修正为 -1.3°，起跑动捕原始读数约 77.3°。
预跑越过经过 (-2.00, -1.50) m 且垂直于前进方向的起跑线时开始计时。目标门中心为
(2.40, 1.15) m，门法向和目标航向均为 5°，目标过门时刻为 14.20 s。

第一次捕获后的 HOLD 在 t=2.60 s 接入预设任务。任务总长 1.25 s，前 0.32 s
从继承指令平滑接至 -0.24 rad/s，随后保持该角速度。任务按时间执行，结束后
基于最新动捕位姿重新交接和捕获。两次捕获均使用从起跑线计时的 T=14.20 s。
第二次保持后的提前释放通过则平滑归零，否则以位姿反馈过门。首次过门后运行
1 s 再发停车指令。捕获检验失败或动捕超时则停车并记录原因。

CSV 和 JSON 摘要默认写入 ~/tcst_b_logs/，capture_index 标记第几次捕获。
任务参数可用 _task_start_s、_task_duration_s、_task_ramp_s、
_task_yaw_rate_rad_s 覆盖，日志目录可用 _log_dir 覆盖。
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
    pose_topic: str = "/vrpn_client_node/car1/pose"
    odom_topic: str = "/car1/odom"
    command_topic: str = "/car1/cmd_vel"
    log_dir: str = "~/tcst_b_logs"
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
    speed_cmd_feedforward_mps: float = 0.414
    mocap_yaw_offset_deg: float = -1.3
    kinematic_offset_m: float = 0.065

    k: float = 1.68
    ell_m: float = 0.30
    handover_s: float = 0.30
    capture_s: float = 1.80
    task_start_s: float = 2.60
    task_duration_s: float = 1.25
    task_ramp_s: float = 0.32
    task_yaw_rate_rad_s: float = -0.24
    capture_exponent: float = 0.68
    hold_gain: float = 1.0
    smooth_y_m: float = 0.20
    smooth_q: float = 0.15
    resource_scale_m: float = 1.0
    hold_resource_target_m: float = 0.65
    hold_resource_gain_per_s: float = 3.0
    min_gate_y_m: float = 0.003
    alignment_rate_per_s: float = 1.60

    release_s: float = 0.16
    release_time_tol_s: float = 0.10
    release_lateral_tol_m: float = 0.008
    release_heading_tol_deg: float = 0.60
    release_max_straight_m: float = 0.40
    release_yaw_rate_tol_rad_s: float = 0.015
    release_settle_time_s: float = 0.15
    release_odom_max_age_s: float = 0.10
    odom_yaw_filter_tau_s: float = 0.06
    coast_after_crossing_s: float = 1.0

    @classmethod
    def from_ros(cls, ros):
        config = cls(**{f.name: ros.get_param("~" + f.name, f.default) for f in fields(cls)})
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
            self.start_heading_tol_deg, self.speed_ref_mps,
            self.speed_cmd_feedforward_mps, self.ell_m, self.handover_s,
            self.capture_s, self.hold_gain, self.smooth_y_m, self.smooth_q,
            self.resource_scale_m, self.hold_resource_gain_per_s,
            self.min_gate_y_m, self.alignment_rate_per_s, self.release_s,
            self.release_max_straight_m, self.release_yaw_rate_tol_rad_s,
            self.release_settle_time_s, self.release_odom_max_age_s,
            self.odom_yaw_filter_tau_s, self.coast_after_crossing_s,
        )
        if min(positive) <= 0 or self.kinematic_offset_m < 0:
            raise ValueError("Durations, speed and margins must be positive")
        if self.hold_resource_target_m <= self.ell_m:
            raise ValueError("The holding reserve target must exceed ell")
        if (
            not 5.0 / 3.0 < self.k < 2.0
            or not 0.5 < self.capture_exponent < 1.0
            or self.target_time_s <= self.handover_s + self.capture_s
        ):
            raise ValueError("Incompatible k, capture exponent or target time")
        capture_window = self.handover_s + self.capture_s
        if not (
            0.0 < self.task_ramp_s < self.task_duration_s
            and self.task_start_s > capture_window
            and self.task_start_s + self.task_duration_s + capture_window < self.target_time_s
        ):
            raise ValueError("The task needs a ramp and a constant-rate interval between the two capture windows")
        if min(self.release_time_tol_s, self.release_lateral_tol_m,
               self.release_heading_tol_deg) < 0:
            raise ValueError("Release tolerances must be nonnegative")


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
    return rate**2 / c.speed_ref_mps * g.y - 2.0 * rate * g.psi


def release_check(t, g, command, c):
    """Check the nominal crossing of the RAW marker during straight continuation."""
    d, v = c.release_s, c.speed_ref_mps
    psi_s = wrap(g.psi + d * command.omega / 2.0 + d**2 * command.rate / 10.0)
    xs = g.x - v * d * math.cos(g.psi)
    ys = g.y - v * d * math.sin(g.psi)
    error = v * d * (d * abs(command.omega) / 2.0 + d**2 * abs(command.rate) / 10.0)
    result = dict(release_pass=False, release_heading_bound_deg=abs(math.degrees(psi_s)),
                  release_position_bound_m=error)
    if g.x <= v * d or xs - error <= 0.0 or abs(psi_s) >= math.pi / 2.0:
        return result

    cos_psi_s = math.cos(psi_s)
    offset = c.kinematic_offset_m
    xs_marker = xs + offset * (1.0 - cos_psi_s)
    ys_marker = ys - offset * math.sin(psi_s)
    straight_hat = xs_marker / cos_psi_s
    straight_upper = (xs_marker + error) / cos_psi_s
    time_hat = t + d + straight_hat / v
    y_hat = ys_marker - xs_marker * math.tan(psi_s)
    time_bound = abs(time_hat - c.target_time_s) + error / (v * cos_psi_s)
    y_bound = abs(y_hat) + error * (1.0 + abs(math.tan(psi_s)))
    result.update(
        release_pass=(time_bound <= c.release_time_tol_s
                      and y_bound <= c.release_lateral_tol_m
                      and result["release_heading_bound_deg"] <= c.release_heading_tol_deg
                      and straight_upper <= c.release_max_straight_m),
        release_time_hat_s=time_hat, release_y_hat_m=y_hat,
        release_time_bound_s=time_bound, release_y_bound_m=y_bound,
        release_straight_upper_m=straight_upper,
    )
    return result


class ExperimentB:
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
        self.nominal_zero_stamp = None
        self.stop_stamp = None
        self.stop_due_stamp = None
        self.previous = None
        self.pose_speed = None
        self.approach_samples = deque(maxlen=max(4, math.ceil(0.4 * config.loop_hz) + 2))
        self.preroll = None
        self.command = Steering()
        self.capture_index = 0
        self.task_mismatch = Steering()
        self.handover_mismatch = Steering()
        self.alignment_mismatch = Steering()
        self.release_entry = Steering()
        self.capture_alpha = 0.0
        self.release_result = {}
        self.release_pass_count = 0
        self.release_stable_since = None
        self.crossing = None
        self.events = []
        self.outcome = None
        self.exit_mode = None
        self.peak_omega = 0.0
        self.event_F_bound = None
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
        self.events.append(dict(mode=mode, stamp=stamp, t_s=self.elapsed(stamp),
                                capture_index=self.capture_index or None, **details))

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
        self.begin_handover(at_line, g, "start line crossed")

    def begin_handover(self, p, g, reason):
        self.capture_index += 1
        self.capture_F_bound = self.capture_Fc = self.nominal_zero_stamp = None
        inherited = self.command
        self.handover_mismatch = Steering(
            inherited.omega - gate_rate(g, self.c),
            inherited.rate - gate_rate_derivative(g, self.c, inherited.omega),
        )
        self.event_F_bound = event_lower_bound(g, self.handover_mismatch, self.c)
        self.change("HANDOVER", p.stamp, reason=reason, marker_x_m=p.x, marker_y_m=p.y,
                    yaw_deg=math.degrees(p.yaw), omega_in_rad_s=inherited.omega,
                    omega_dot_in_rad_s2=inherited.rate, Theta_s=g.clock, F_m=g.F,
                    x_kin_m=g.x, Y_m=g.Y, Q=g.Q, event_F_lower_m=self.event_F_bound)

    def begin_task(self, p, g):
        inherited = self.command
        self.task_mismatch = Steering(inherited.omega - self.c.task_yaw_rate_rad_s, inherited.rate)
        self.command = Steering(inherited.omega, inherited.rate)
        self.change("TASK", p.stamp, marker_x_m=p.x, marker_y_m=p.y,
                    yaw_deg=math.degrees(p.yaw), omega_in_rad_s=inherited.omega,
                    omega_dot_in_rad_s2=inherited.rate, Theta_s=g.clock, F_m=g.F)

    def try_release(self, p, g, command, reason, now, odom_stamp, filtered_yaw_rate):
        c = self.c
        odom_fresh = (odom_stamp is not None and filtered_yaw_rate is not None
                      and 0.0 <= now - odom_stamp <= c.release_odom_max_age_s)
        measured_ok = (odom_fresh and abs(math.degrees(g.psi)) <= c.release_heading_tol_deg
                       and abs(filtered_yaw_rate) <= c.release_yaw_rate_tol_rad_s)
        if not measured_ok:
            self.release_stable_since = None
        elif self.release_stable_since is None:
            self.release_stable_since = p.stamp
        stable_s = 0.0 if self.release_stable_since is None else p.stamp - self.release_stable_since
        settled = measured_ok and stable_s + 1e-9 >= c.release_settle_time_s
        self.release_result = release_check(self.elapsed(p.stamp), g, command, c)
        self.release_result.update(release_odom_fresh=odom_fresh, release_stable_s=stable_s,
                                   release_settled=settled)
        if g.x <= c.speed_ref_mps * (c.release_s + max(0.0, now - p.stamp)):
            self.release_result["release_pass"] = False
        if self.release_result["release_pass"] and measured_ok:
            self.release_pass_count += 1
        else:
            self.release_pass_count = 0
        # A single noisy pose may satisfy the nominal release test.
        if not settled or self.release_pass_count < 3:
            return False
        self.exit_mode = reason
        self.release_entry = command
        self.change("RELEASE", now, reason=reason, pose_t_s=self.elapsed(p.stamp),
                    heading_error_deg=math.degrees(g.psi),
                    filtered_yaw_rate_rad_s=filtered_yaw_rate, **self.release_result)
        return True

    def enter_alignment(self, p, g, now, reason):
        details = dict(x_kin_m=g.x, Y_m=g.Y, Q=g.Q, F_m=g.F, Theta_s=g.clock,
                       **self.release_result)
        if self.marker_gate(p)[0] <= 0.0 or abs(g.psi) >= math.pi / 2.0:
            self.end("ABORT", "terminal state cannot approach the gate plane", now, **details)
            return
        inherited = self.command
        self.alignment_mismatch = Steering(
            inherited.omega - alignment_yaw_rate(g, self.c),
            inherited.rate - alignment_yaw_rate_derivative(g, inherited.omega, self.c),
        )
        self.release_pass_count = 0
        self.release_stable_since = None
        self.change("ALIGN", p.stamp, reason=reason, **details)

    def observe_crossing(self, prev, p, now):
        a, b = self.marker_gate(prev)[0], self.marker_gate(p)[0]
        at_gate = crossing_pose(prev, p, a, b)
        if at_gate is None:
            return
        t = self.elapsed(at_gate.stamp)
        if self.mode in ("HOLD", "ALIGN"):
            self.exit_mode = "closed_loop_crossing"
        self.crossing = dict(
            stamp=at_gate.stamp, t_s=t, time_error_s=t - self.c.target_time_s,
            marker_x_m=at_gate.x, marker_y_m=at_gate.y,
            lateral_error_m=self.marker_gate(at_gate)[1],
            yaw_deg=math.degrees(at_gate.yaw),
            yaw_raw_deg=math.degrees(at_gate.measured_yaw),
            heading_error_deg=math.degrees(wrap(at_gate.yaw - self.goal_yaw)),
            from_mode=self.mode,
        )
        if self.capture_index != 2 or self.mode not in ("HOLD", "ALIGN", "STRAIGHT", "RELEASE"):
            self.end("ABORT", "crossed the gate before completing the second capture", now)
            return
        self.stop_due_stamp = at_gate.stamp + self.c.coast_after_crossing_s
        self.command = Steering()
        self.change("POST_CROSS", at_gate.stamp, from_mode=self.crossing["from_mode"],
                    reason=self.exit_mode,
                    time_error_s=self.crossing["time_error_s"],
                    lateral_error_m=self.crossing["lateral_error_m"],
                    heading_error_deg=self.crossing["heading_error_deg"])

    def process_pose(self, p, now, odom_stamp=None, filtered_yaw_rate=None):
        prev = self.previous
        if self.finished or (prev is not None and p.stamp <= prev.stamp):
            return False
        self.previous = p
        if prev is not None:
            if p.stamp - prev.stamp > self.c.pose_watchdog_s:
                self.release_stable_since = None
                self.release_pass_count = 0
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
        if self.mode == "TASK":
            if dt + 1e-9 < c.task_duration_s:
                correction = bridge_correction(dt, c.task_ramp_s, self.task_mismatch)
                self.command = Steering(c.task_yaw_rate_rad_s + correction.omega, correction.rate)
                return True
            if not self.compatible(g):
                self.end("ABORT", "incompatible gate state at the end of the scripted task", now,
                         x_kin_m=g.x, Y_m=g.Y, Q=g.Q, F_m=g.F, Theta_s=g.clock)
                return True
            self.begin_handover(p, g, "scripted task ended")
            dt = 0.0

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
            self.nominal_zero_stamp = self.start_stamp + c.target_time_s - g.F / c.speed_ref_mps
            self.change("HOLD", p.stamp, Theta_c_s=g.clock, Fc_m=g.F,
                        nominal_zero_s=self.elapsed(self.nominal_zero_stamp))

        if self.mode == "HOLD":
            if self.capture_index == 1:
                if now + 1e-9 >= self.nominal_zero_stamp or not self.compatible(g) or g.F <= 0.0:
                    self.end("ABORT", "initial holding left its working domain before the scripted task",
                             now, x_kin_m=g.x, Y_m=g.Y, Q=g.Q, F_m=g.F, Theta_s=g.clock)
                elif self.elapsed(p.stamp) + 1e-9 >= c.task_start_s:
                    self.begin_task(p, g)
                else:
                    self.command = holding_command(g, c)
                return True
            if now + 1e-9 >= self.nominal_zero_stamp:
                self.enter_alignment(p, g, now, "nominal zero time reached")
            elif self.compatible(g) and g.F > 0.0:
                self.command = holding_command(g, c)
                self.try_release(p, g, self.command, "early_release", now,
                                 odom_stamp, filtered_yaw_rate)
            elif not self.try_release(p, g, self.command, "early_release_from_last_valid_command",
                                      now, odom_stamp, filtered_yaw_rate):
                self.enter_alignment(p, g, now, "holding state left the reserve or half-angle domain")
        elif self.mode == "ALIGN":
            if self.marker_gate(p)[0] <= 0.0 or abs(g.psi) >= math.pi / 2.0:
                self.end("ABORT", "terminal alignment cannot approach the gate plane", now)
            else:
                a = bridge_correction(dt, c.release_s, self.alignment_mismatch)
                w = alignment_yaw_rate(g, c) + a.omega
                self.command = Steering(w, alignment_yaw_rate_derivative(g, w, c) + a.rate)
                self.try_release(p, g, self.command, "early_release_after_alignment_recovery",
                                 now, odom_stamp, filtered_yaw_rate)
        return True

    def start_straight(self, now):
        self.command = Steering()
        details = {}
        if self.previous is not None:
            details["straight_start_x_gate_m"] = self.marker_gate(self.previous)[0]
        self.change("STRAIGHT", now, reason=self.exit_mode, **details)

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
            return
        if self.mode == "RELEASE":
            dt = now - self.phase_stamp
            if dt + 1e-9 >= self.c.release_s:
                self.start_straight(now)
            else:
                self.command = bridge_correction(dt, self.c.release_s, self.release_entry)

    def row(self, p, now, stamp_source, fresh, odom, events):
        odom_stamp, ov, ow, filtered_ow = odom
        cx, cy = self.kin_point(p) if p else (None, None)
        xm, ym = self.marker_gate(p) if p else (None, None)
        along, lateral = self.start_line(p) if p and self.start_stamp is None else (None, None)
        g = self.geometry(p, self.elapsed(p.stamp)) if p and self.start_stamp is not None else None
        sigma = wrap(g.psi - math.atan2(g.y, g.x)) if g and xm > 0 else None
        active = self.mode in ("HANDOVER", "CAPTURE", "HOLD", "TASK", "ALIGN") or (
            self.mode == "ABORT" and self.crossing is None
        )
        nominal_zero_s = (self.elapsed(self.nominal_zero_stamp)
                          if self.nominal_zero_stamp is not None else None)
        return dict(
            ros_time_s=now, pose_stamp_s=p.stamp if p else None,
            t_s=self.elapsed(p.stamp) if p else None,
            t_command_s=self.elapsed(now), pose_age_s=now - p.stamp if p else None,
            pose_stamp_source=stamp_source, fresh_pose=int(fresh), phase=self.mode,
            capture_index=self.capture_index or None,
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
            speed_cmd_mps=self.speed_command, speed_ref_mps=self.c.speed_ref_mps,
            speed_mocap_est_mps=self.pose_speed, speed_odom_mps=ov, omega_odom_rad_s=ow,
            omega_odom_filtered_rad_s=filtered_ow,
            odom_age_s=now - odom_stamp if odom_stamp is not None else None,
            target_time_s=self.c.target_time_s, event_F_lower_m=self.event_F_bound,
            capture_F_lower_m=self.capture_F_bound, Fc_m=self.capture_Fc,
            # Legacy key used by the side-by-side trial plots.
            forced_zero_time_s=nominal_zero_s,
            crossing_time_s=self.crossing["t_s"] if self.crossing else None,
            release_pass_count=self.release_pass_count,
            **self.release_result,
        )


RELEASE_FIELDS = (
    "release_pass", "release_heading_bound_deg", "release_position_bound_m",
    "release_time_hat_s", "release_y_hat_m", "release_time_bound_s", "release_y_bound_m",
    "release_straight_upper_m", "release_odom_fresh", "release_stable_s", "release_settled",
)


class RosExperiment:
    def __init__(self, ros, config, pose_type, odom_type, twist_type):
        self.ros, self.c, self.Twist = ros, config, twist_type
        self.experiment = ExperimentB(config)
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
        prefix = datetime.now().strftime("B_%Y%m%d_%H%M%S_%f")
        self.csv_path = folder / (prefix + ".csv")
        self.summary_path = folder / (prefix + "_summary.json")
        self.publisher = ros.Publisher(config.command_topic, twist_type, queue_size=1)
        self.pose_sub = ros.Subscriber(config.pose_topic, pose_type, self.pose_callback, queue_size=1)
        self.odom_sub = ros.Subscriber(config.odom_topic, odom_type, self.odom_callback, queue_size=1)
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
        speed = math.hypot(twist.linear.x, twist.linear.y)
        yaw_rate = twist.angular.z
        yaw_rate = yaw_rate if math.isfinite(yaw_rate) else None
        with self.measure_lock:
            stamp = self.ros.get_time()
            previous_stamp, _, _, previous_filtered = self.odom
            filtered = yaw_rate
            if previous_stamp is not None and previous_filtered is not None and yaw_rate is not None:
                dt = stamp - previous_stamp
                if 0.0 < dt <= self.c.release_odom_max_age_s:
                    weight = -math.expm1(-dt / self.c.odom_yaw_filter_tau_s)
                    filtered = previous_filtered + weight * (yaw_rate - previous_filtered)
            self.odom = stamp, speed if math.isfinite(speed) else None, yaw_rate, filtered

    def publish(self, speed, omega):
        with self.output_lock:
            if self.output_stopped:
                return
            cmd = self.Twist()
            cmd.linear.x, cmd.angular.z = speed, omega
            self.publisher.publish(cmd)

    def stop_output(self):
        with self.output_lock:
            if not self.output_stopped:
                self.output_stopped = True
                self.publisher.publish(self.Twist())

    def save_summary(self):
        e = self.experiment
        nominal_zero_s = (e.elapsed(e.nominal_zero_stamp)
                          if e.nominal_zero_stamp is not None else None)
        summary = dict(
            configuration=asdict(self.c), outcome=e.outcome, exit_mode=e.exit_mode,
            csv_file=str(self.csv_path), start_stamp_s=e.start_stamp,
            preroll=e.preroll, crossing=e.crossing, stop_stamp_s=e.stop_stamp,
            stop_time_s=e.elapsed(e.stop_stamp) if e.stop_stamp is not None else None,
            post_crossing_duration_s=(e.stop_stamp - e.crossing["stamp"]
                                      if e.stop_stamp is not None and e.crossing else None),
            stop_due_stamp_s=e.stop_due_stamp,
            peak_abs_omega_cmd_rad_s=e.peak_omega, Fc_m=e.capture_Fc,
            nominal_zero_time_s=nominal_zero_s, forced_zero_time_s=nominal_zero_s,
            events=e.events,
        )
        self.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8")

    def run(self):
        ros, e, c = self.ros, self.experiment, self.c
        rate = ros.Rate(c.loop_hz)
        started = ros.get_time()
        raw_start = math.degrees(wrap(e.start_yaw - math.radians(c.mocap_yaw_offset_deg)))
        ros.loginfo("B: marker staging near (%.3f, %.3f) m, heading %.1f deg (raw NOKOV %.1f deg)",
                    c.start_marker_x_m - c.nominal_preroll_m * e.start_h[0],
                    c.start_marker_y_m - c.nominal_preroll_m * e.start_h[1],
                    c.start_heading_deg, raw_start)
        ros.loginfo("B: gate center (%.3f, %.3f) m, heading %.1f deg, target time %.2f s",
                    c.target_marker_x_m, c.target_marker_y_m, c.target_heading_deg, c.target_time_s)
        ros.loginfo("B task: starts at %.2f s, duration %.2f s, ramp %.2f s, yaw rate %+.3f rad/s",
                    c.task_start_s, c.task_duration_s, c.task_ramp_s, c.task_yaw_rate_rad_s)
        ros.loginfo("B calibration: yaw offset %+.1f deg, speed cmd %.3f m/s, reference %.3f m/s",
                    c.mocap_yaw_offset_deg, c.speed_cmd_feedforward_mps, c.speed_ref_mps)
        ros.loginfo("B holding: restore reserve below %.3f m, negative clock correction stops at %.3f m",
                    c.hold_resource_target_m, c.ell_m)
        ros.loginfo("B early release: pre-gate straight distance <= %.3f m (nominal prediction)",
                    c.release_max_straight_m)
        ros.loginfo("B release settling: heading <= %.2f deg and filtered yaw rate <= %.3f rad/s for %.2f s",
                    c.release_heading_tol_deg, c.release_yaw_rate_tol_rad_s, c.release_settle_time_s)
        ros.loginfo("B terminal: the nominal zero time is a reference. Pose feedback can continue to the gate.")
        ros.loginfo("B pose limits (lateral, heading): staging %.3f m / %.1f deg; start line %.3f m / %.1f deg",
                    c.staging_lateral_tol_m, c.staging_heading_tol_deg,
                    c.start_lateral_tol_m, c.start_heading_tol_deg)
        ros.loginfo("B CSV: %s | summary: %s", self.csv_path, self.summary_path)
        header = tuple(e.row(None, started, None, False, self.odom, ())) + RELEASE_FIELDS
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
                        fresh = e.process_pose(pose, now, odom_stamp=odom[0], filtered_yaw_rate=odom[3])
                        e.tick(now)
                    if e.preroll is not None and previous_preroll is None:
                        ros.loginfo("B preroll: %s", e.preroll)

                    if not all(map(math.isfinite, (e.command.omega, e.command.rate))):
                        e.end("ABORT", "non-finite angular command", now)
                    self.publish(e.speed_command, e.command.omega)
                    if e.start_stamp is not None:
                        e.peak_omega = max(e.peak_omega, abs(e.command.omega))
                    events = e.events[self.logged_events:]
                    for event in events:
                        ros.loginfo("B %s at t=%s [capture %s] %s", event["mode"], event["t_s"],
                                    event["capture_index"], event.get("reason", ""))
                        if event["mode"] == "HOLD":
                            ros.loginfo("B capture %d completed: Theta_c=%.4f s, Fc=%.3f m",
                                        event["capture_index"], event["Theta_c_s"], event["Fc_m"])
                        if event["mode"] == "POST_CROSS":
                            ros.loginfo("B gate errors: time %+.4f s, lateral %+.4f m, heading %+.2f deg",
                                        event["time_error_s"], event["lateral_error_m"], event["heading_error_deg"])
                        if "straight_start_x_gate_m" in event:
                            ros.loginfo("B straight starts %.3f m before the gate",
                                        event["straight_start_x_gate_m"])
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
            ros.loginfo("B %s | CSV: %s | summary: %s", e.outcome, self.csv_path, self.summary_path)
            time.sleep(0.06)


def main():
    import rospy
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import Odometry

    rospy.init_node("tcst_gate_B", anonymous=True)
    config = Config.from_ros(rospy)
    RosExperiment(rospy, config, PoseStamped, Odometry, Twist).run()


if __name__ == "__main__":
    main()

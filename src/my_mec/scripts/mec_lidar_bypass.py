#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS 1 car6 实验。N10P 触发绕箱，随后恒速接入终端穿门。

纸箱中心 (0, -1.00) m，箱边平行于动捕坐标轴。
车中心放在 (-2.00, -1.00) m，车头朝动捕 +X。
虚拟门中心 (2.35, -0.74) m，过门方向 -20 度。
车尾沿 +X 超过保守箱后缘 0.15 m 时，立即切入过门流程。
rosrun my_mec mec_lidar_gate.py 默认行驶，起步请求过门时刻为 32.60 s。
交接完成后检查该时刻能否保留。标称捕获不可行时改用当前状态估计的时刻。
_target_time_s 可指定从起步算起的请求时刻，设为 0 时直接在线选时。
越箱后对准段可用短时位姿外推，雷达须连续有效，且仅以实测位姿确认过门。
正常过门后以原速续行 1 s 再停车。
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


CAR_HALF_LENGTH = 0.27 / 2.0
CAR_HALF_WIDTH = 0.17 / 2.0
LIDAR_FORWARD = CAR_HALF_LENGTH - 0.10
BOX_HALF = 0.60 / 2.0
BOX_PLACEMENT_PAD = 0.05

START_X = -2.00
LATEST_TRIGGER_X = -1.42
# Earlier detection leaves room for two observations during constant-speed travel.
FRONT_WINDOW_MAX = 1.35
SHIFT = 0.75
SHIFT_LENGTH = 1.35
SPEED = 0.15
# Moderate heading feedback for the measured delayed steering response.
LATERAL_GAIN = 1.40
HEADING_GAIN = 0.75
CURVATURE_PREVIEW_S = 1.00
PREVIEW_BLEND_LENGTH = 0.08

LOOP_PERIOD = 0.02
POSE_FRESH_AGE = 0.18
POSE_MAX_AGE = 0.28
POSE_BRIDGE_START_AGE = 0.12
POSE_BRIDGE_MAX_AGE = 0.45
POSE_YAW_WINDOW = 0.16
POSE_BRIDGE_MIN_REAR_GAP = 0.30
POSE_BRIDGE_MIN_GATE_X = 0.25
SCAN_FRESH_AGE = 0.28
SCAN_FRESH_RX_GAP = 0.18
SCAN_TRIGGER_MAX_AGE = 0.50
SCAN_CONFIRM_INTERVAL = 0.35
SCAN_MAX_AGE = 0.80
SCAN_MAX_RX_GAP = 0.70
SCAN_TRACK_MAX_AGE = SCAN_TRIGGER_MAX_AGE + SCAN_MAX_RX_GAP
GAP_STOP = 0.09
TRIAL_TIMEOUT = 55.0

K_GATE = 1.68
MIN_RESOURCE = 0.25
MIN_GATE_Y = 0.025
MIN_GATE_Q = 0.035
GATE_STEERING_LIMIT = 0.40
HANDOVER_DURATION = 0.60
CAPTURE_DURATION = 1.00
CAPTURE_EXPONENT = 0.61
ALIGN_LOOKAHEAD = 0.60
ALIGN_DURATION = 0.45
ALIGN_RATE = 0.57
ALIGN_YAW_DAMPING = 0.55
ALIGN_STEERING_LIMIT = 0.26
COAST_DURATION = 1.0
TIME_TOLERANCE = 0.20
LATERAL_TOLERANCE = 0.05
HEADING_TOLERANCE_DEG = 2.0


@dataclass(frozen=True)
class Config:
    pose_topic: str = "/vrpn_client_node/car6/pose"
    command_topic: str = "/car6/cmd_vel"
    scan_topic: str = "/scan"
    box_x_m: float = 0.0
    box_y_m: float = -1.0
    gate_x_m: float = 2.35
    gate_y_m: float = -0.74
    gate_yaw_deg: float = -20.0
    rear_clearance_m: float = 0.15
    target_time_s: float = 32.60
    mocap_yaw_offset_deg: float = 0.0
    lidar_left_offset_m: float = 0.0
    log_dir: str = "~/tcst_mec_lidar_gate_logs"
    drive: bool = True

    @classmethod
    def from_ros(cls, ros):
        defaults = cls()
        values = {key: ros.get_param("~" + key, value) for key, value in asdict(defaults).items()}
        for key, default in asdict(defaults).items():
            if isinstance(default, float):
                values[key] = float(values[key])
                if not math.isfinite(values[key]):
                    raise ValueError(f"参数 {key} 不是有限数")
        if not isinstance(values["drive"], bool):
            raise ValueError("Use _drive:=true or _drive:=false")
        if values["rear_clearance_m"] <= 0.0 or values["target_time_s"] < 0.0:
            raise ValueError("车尾净空阈值应为正数，目标时间应为非负数")
        return cls(**values)


@dataclass(frozen=True)
class Pose:
    # Coordinates are expressed in the world axes with the box center as origin.
    x: float
    y: float
    yaw: float
    stamp: float
    rx: float


@dataclass(frozen=True)
class Scan:
    seq: int
    stamp: float
    rx: float
    points: tuple[tuple[float, float], ...]
    front_points: int
    front_x: float | None
    stop_points: int

    def follows(self, previous):
        return previous is not None and 0.0 < self.stamp - previous.stamp <= SCAN_CONFIRM_INTERVAL


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def measured_yaw_rate(pose, earlier):
    if earlier is None or earlier.stamp >= pose.stamp:
        return None
    omega = wrap(pose.yaw-earlier.yaw) / (pose.stamp-earlier.stamp)
    return omega if abs(omega) <= GATE_STEERING_LIMIT + 0.10 else None


def smoothstep(r):
    r = min(1.0, max(0.0, r))
    return r*r*(3.0-2.0*r)


def smooth_blend(r):
    r = min(1.0, max(0.0, r))
    return r**3 * (10.0 + r * (-15.0 + 6.0*r))


def scan_from_ranges(ranges, start, step, range_min, range_max, seq, stamp, rx, lidar_left):
    points = []
    front_xs = []
    stop_count = 0
    for i, distance in enumerate(ranges):
        if not math.isfinite(distance) or not range_min <= distance <= range_max:
            continue
        angle = start + i * step
        # The reported laser frame points rearward and rightward.
        x = -distance * math.cos(angle)
        y = -distance * math.sin(angle)
        points.append((x, y))
        if 0.20 <= x <= FRONT_WINDOW_MAX and abs(y) <= 0.25:
            front_xs.append(x)
        body_x = x + LIDAR_FORWARD
        body_y = y + lidar_left
        if 0.04 <= body_x <= 0.37 and abs(body_y) <= 0.15:
            stop_count += 1
    return Scan(seq, stamp, rx, tuple(points), len(front_xs), min(front_xs, default=None), stop_count)


def box_face_returns(pose, scan, lidar_left):
    cosine, sine = math.cos(pose.yaw), math.sin(pose.yaw)
    returns = []
    for lx, ly in scan.points:
        bx, by = lx + LIDAR_FORWARD, ly + lidar_left
        x = pose.x + cosine * bx - sine * by
        y = pose.y + sine * bx + cosine * by
        if abs(x + BOX_HALF) <= 0.10 and abs(y) <= 0.44:
            returns.append((x, y))
    return returns


def body_extents(yaw):
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return CAR_HALF_LENGTH * c + CAR_HALF_WIDTH * s, CAR_HALF_LENGTH * s + CAR_HALF_WIDTH * c


def box_gap(pose, padding=0.0):
    # Separation of the body bounding rectangle and the box in the world axes.
    hx, hy = body_extents(pose.yaw)
    half = BOX_HALF + padding
    dx = max(0.0, abs(pose.x) - hx - half)
    dy = max(0.0, abs(pose.y) - hy - half)
    return math.hypot(dx, dy)


def rear_gap(pose):
    hx, _ = body_extents(pose.yaw)
    return pose.x - hx - BOX_HALF - BOX_PLACEMENT_PAD


def gate_coordinates(pose, config):
    dx = config.gate_x_m - config.box_x_m - pose.x
    dy = config.gate_y_m - config.box_y_m - pose.y
    heading = math.radians(config.gate_yaw_deg)
    cos, sin = math.cos(heading), math.sin(heading)
    return cos*dx + sin*dy, -sin*dx + cos*dy, wrap(pose.yaw - heading)


@dataclass(frozen=True)
class GateState:
    x: float
    y: float
    psi: float
    Q: float
    clock: float
    resource: float | None

    @property
    def usable(self):
        return (self.x > 0.0 and abs(self.y) >= MIN_GATE_Y and self.Q >= MIN_GATE_Q
                and self.resource is not None and self.resource >= MIN_RESOURCE)

    @classmethod
    def evaluate(cls, x, y, psi, elapsed, speed):
        q = math.tan(psi/2.0)
        Q = math.copysign(1.0, y) * q
        clock = elapsed + (x + y*q/K_GATE)/speed
        resource = None
        if Q > 1e-9 and y != 0.0:
            resource = x + y*q/(2.0*K_GATE) - abs(y)/(2.0*(2.0-K_GATE)*Q)
        return cls(x, y, psi, Q, clock, resource)


def gate_rate(state, speed, u=0.0):
    return speed * (-(K_GATE-1.0)*math.sin(state.psi)**2
                    + K_GATE*(1.0+math.cos(state.psi))*u) / state.y


def capture_input(error, initial_error, dt):
    r = min(1.0, max(0.0, dt/CAPTURE_DURATION))
    slope = 30.0 * r*r * (1.0-r)**2
    remaining = max(0.0, 1.0-smooth_blend(r))
    exponent = 1.0/(1.0-CAPTURE_EXPONENT)
    error_ref = initial_error * remaining**exponent
    u_ref = initial_error * exponent * slope/CAPTURE_DURATION * remaining**(exponent-1.0)
    # This gives the nominal capture input on its exact solution. Linear
    # feedback on deviations avoids large yaw commands from sampled clock noise.
    return u_ref + 0.25*slope*(error-error_ref)


def capture_rejection(state, elapsed, speed, requested):
    """Return the reason for rejecting a time on the nominal capture model."""
    if requested < elapsed + state.x/speed:
        return "请求早于当前参考速度下的最早过门时刻"
    e0 = requested - state.clock
    steps = round(CAPTURE_DURATION/LOOP_PERIOD)
    x, y, psi = state.x, state.y, state.psi
    for i in range(steps+1):
        dt = i * LOOP_PERIOD
        g = GateState.evaluate(x, y, psi, elapsed+dt, speed)
        if not g.usable or abs(psi) >= math.pi/2.0:
            return "标称捕获会越出门场可用区"
        omega = gate_rate(g, speed, capture_input(requested-g.clock, e0, dt))
        if not math.isfinite(omega) or abs(omega) > GATE_STEERING_LIMIT:
            return "标称捕获的角速度超过门场限值"
        x -= LOOP_PERIOD*speed*math.cos(psi)
        y -= LOOP_PERIOD*speed*math.sin(psi)
        psi += LOOP_PERIOD*omega
    return None


def holding_input(state, target, speed):
    error = target - state.clock
    Y, Q = abs(state.y), state.Q
    taper = Y/(Y+0.20) * Q**2/(Q**2+0.15**2)
    gamma = -math.expm1(-(state.resource-MIN_RESOURCE)) if error < 0.0 else 1.0
    coefficient = 0.5*speed*(1.0+K_GATE/((2.0-K_GATE)*Q**2))
    return 0.625*taper*gamma*error + max(0.0, 0.45-state.resource)/coefficient


def path_at(x, start):
    """Return reference lateral position and its first two spatial derivatives."""
    if start is None or x <= start:
        return 0.0, 0.0, 0.0
    r = (x - start) / SHIFT_LENGTH
    if r >= 1.0:
        return SHIFT, 0.0, 0.0
    blend = r**4 * (35.0 + r * (-84.0 + r * (70.0 - 20.0*r)))
    slope = 140.0 * r**3 * (1.0-r)**3
    second = 420.0 * r**2 * (1.0-r)**2 * (1.0-2.0*r)
    return SHIFT * blend, SHIFT * slope / SHIFT_LENGTH, SHIFT * second / SHIFT_LENGTH**2


def steering(pose, path, speed, *, path_start=None):
    target_y, slope, curvature_term = path
    lateral_error = pose.y - target_y
    tangent = slope - LATERAL_GAIN * lateral_error
    target_yaw = math.atan(tangent)
    vx = speed * math.cos(pose.yaw)
    vy = speed * math.sin(pose.yaw)

    # Advance the path curvature cue while evaluating feedback at the measured pose.
    future_slope = slope
    if path_start is not None:
        lead_weight = smoothstep((pose.x - path_start) / PREVIEW_BLEND_LENGTH)
        future_x = pose.x + CURVATURE_PREVIEW_S * max(0.0, vx) * lead_weight
        _, future_slope, curvature_term = path_at(future_x, path_start)
    future_tangent = future_slope - LATERAL_GAIN * lateral_error
    curvature_rate = curvature_term * vx / (1.0 + future_tangent * future_tangent)
    lateral_rate = -LATERAL_GAIN * (vy - slope * vx) / (1.0 + tangent * tangent)
    return curvature_rate + lateral_rate + HEADING_GAIN*wrap(target_yaw - pose.yaw)


class GateRun:
    def __init__(self, config):
        self.config = config
        self.phase = "APPROACH"
        self.reason = ""
        self.shift_start_x = None
        self.prev_scan = None
        self.hit_streak = 0
        self.trigger = None
        self.gate_entry = None
        self.crossing = None
        self.last_pose = None
        self.min_gap = math.inf
        self.peak_omega = 0.0
        self.previous_pose = None
        self.speed_samples = deque()
        self.start_stamp = None
        self.speed_ref = SPEED
        self.target_time = None
        self.time_plan = None
        self.capture_error = 0.0
        self.capture_end = None
        self.align_reason = None
        self.phase_start = 0.0
        self.align_omega = 0.0
        self.last_omega = 0.0
        self.gate_state = None

    def finish(self, phase, reason):
        self.phase, self.reason = phase, reason
        return 0.0, 0.0

    def event_pose(self, pose, t):
        return {
            "t_s": t, "pose_stamp_s": pose.stamp,
            "x_m": pose.x + self.config.box_x_m, "y_m": pose.y + self.config.box_y_m,
            "yaw_deg": math.degrees(pose.yaw),
        }

    def observe_scan(self, scan):
        prev = self.prev_scan
        if prev is not None and scan.stamp <= prev.stamp:
            return
        if scan.front_points >= 3:
            self.hit_streak = self.hit_streak + 1 if scan.follows(prev) else 1
        else:
            self.hit_streak = 0
        self.prev_scan = scan

    def remember_speed(self, pose):
        samples = self.speed_samples
        if not samples or pose.stamp > samples[-1].stamp:
            samples.append(pose)
            while len(samples) > 1 and pose.stamp-samples[1].stamp >= 1.5:
                samples.popleft()

    def begin_gate(self, pose, elapsed, bypass_omega):
        old = self.speed_samples[0]
        duration = pose.stamp - old.stamp
        if duration >= 1.0:
            heading = old.yaw + 0.5*wrap(pose.yaw-old.yaw)
            estimate = ((pose.x-old.x)*math.cos(heading)
                        + (pose.y-old.y)*math.sin(heading))/duration
            if 0.8*SPEED <= estimate <= 1.2*SPEED:
                self.speed_ref = estimate
        self.speed_samples.clear()
        state = GateState.evaluate(*gate_coordinates(pose, self.config), elapsed, self.speed_ref)
        self.gate_entry = dict(
            self.event_pose(pose, elapsed), rear_gap_m=rear_gap(pose),
            box_gap_lower_bound_m=box_gap(pose, BOX_PLACEMENT_PAD),
            gate_x_m=state.x, gate_y_m=state.y, gate_psi_deg=math.degrees(state.psi),
            F_m=state.resource, Theta_s=state.clock, omega_cmd_rad_s=bypass_omega,
        )
        self.phase, self.phase_start = "HANDOVER", elapsed

    def record_time_plan(self, elapsed, nominal, adopted, decision, reason):
        self.target_time = adopted
        self.time_plan = {
            "decision": decision,
            "reason": reason,
            "t_s": elapsed,
            "requested_time_s": self.config.target_time_s or None,
            "nominal_time_s": nominal,
            "adopted_time_s": adopted,
        }

    def choose_time(self, state, elapsed):
        requested = self.config.target_time_s
        nominal = state.clock
        self.phase, self.phase_start = "HOLD", elapsed
        if requested == 0.0:
            self.record_time_plan(elapsed, nominal, nominal, "auto", "按交接后的实测状态选时")
            return
        error = requested-nominal
        correction_needed = abs(error) > 1e-8
        rejection = capture_rejection(state, elapsed, self.speed_ref, requested) if correction_needed else None
        if rejection is not None:
            self.record_time_plan(elapsed, nominal, nominal, "retimed", rejection)
            return
        reason = "标称捕获筛查通过" if correction_needed else "请求时刻与名义时刻一致"
        self.record_time_plan(elapsed, nominal, requested, "requested", reason)
        if correction_needed:
            self.capture_error = error
            self.phase = "CAPTURE"

    def begin_align(self, state, elapsed, reason):
        if self.target_time is None:
            estimate = elapsed + state.x/self.speed_ref
            decision = "retimed" if self.config.target_time_s > 0.0 else "align_estimate"
            self.record_time_plan(elapsed, estimate, estimate, decision, reason)
        self.phase, self.phase_start = "ALIGN", elapsed
        self.align_reason, self.align_omega = reason, self.last_omega

    def align_command(self, y, psi, elapsed, yaw_rate):
        weight = smooth_blend((elapsed-self.phase_start)/ALIGN_DURATION)
        omega = (ALIGN_RATE**2/self.speed_ref*y - 2.0*ALIGN_RATE*psi
                 - ALIGN_YAW_DAMPING*(yaw_rate or 0.0))
        omega = max(-ALIGN_STEERING_LIMIT, min(ALIGN_STEERING_LIMIT, omega))
        return (1.0-weight)*self.align_omega + weight*omega

    def alignment_prediction(self, pose, yaw_rate, age):
        if yaw_rate is None or rear_gap(pose) < POSE_BRIDGE_MIN_REAR_GAP:
            return None
        x, y, psi = gate_coordinates(pose, self.config)
        if x < POSE_BRIDGE_MIN_GATE_X or abs(y) > 0.10 or abs(psi) > math.radians(35.0):
            return None
        distance = self.speed_ref*age
        heading = pose.yaw + 0.5*yaw_rate*age
        return Pose(pose.x + distance*math.cos(heading),
                    pose.y + distance*math.sin(heading),
                    wrap(pose.yaw + yaw_rate*age), pose.stamp+age, pose.rx)

    def observe_crossing(self, previous, pose, state):
        prev_x = gate_coordinates(previous, self.config)[0]
        r = prev_x/(prev_x-state.x)
        crossing = Pose(
            previous.x + r*(pose.x-previous.x),
            previous.y + r*(pose.y-previous.y),
            wrap(previous.yaw + r*wrap(pose.yaw-previous.yaw)),
            previous.stamp + r*(pose.stamp-previous.stamp), pose.rx,
        )
        t_cross = crossing.stamp-self.start_stamp
        _, y, psi = gate_coordinates(crossing, self.config)
        heading_error = math.degrees(psi)
        time_error = None if self.target_time is None else t_cross-self.target_time
        requested = self.config.target_time_s
        self.crossing = dict(
            self.event_pose(crossing, t_cross), from_phase=self.phase,
            lateral_error_m=-y, heading_error_deg=heading_error, time_error_s=time_error,
            requested_time_error_s=t_cross-requested if requested > 0.0 else None,
            lateral_ok=abs(y) <= LATERAL_TOLERANCE,
            heading_ok=abs(heading_error) <= HEADING_TOLERANCE_DEG,
            time_ok=time_error is not None and abs(time_error) <= TIME_TOLERANCE,
        )
        self.phase = "POST_CROSS"

    def terminal_step(self, pose, previous, elapsed, bypass_omega=None, *, yaw_rate=None):
        g = self.gate_state = GateState.evaluate(
            *gate_coordinates(pose, self.config), elapsed, self.speed_ref)
        if g.x <= 0.0:
            if previous is None or gate_coordinates(previous, self.config)[0] <= 0.0:
                return self.finish("ABORT", "门线交越前缺少有效的上游位姿")
            self.observe_crossing(previous, pose, g)
            return self.advance(0.0)
        if abs(g.psi) >= math.pi/2.0:
            return self.finish("ABORT", "车辆当前航向无法向前接近门线")

        dt = elapsed-self.phase_start
        if self.phase == "HANDOVER":
            if g.usable:
                omega = gate_rate(g, self.speed_ref)
                if abs(omega) <= GATE_STEERING_LIMIT:
                    if dt < HANDOVER_DURATION:
                        weight = smooth_blend(dt/HANDOVER_DURATION)
                        return self.advance((1.0-weight)*bypass_omega + weight*omega)
                    self.choose_time(g, elapsed)
                    return self.advance(omega)
            if dt == 0.0:
                self.last_omega = bypass_omega
            self.begin_align(g, elapsed, "门场接入条件不足，直接闭环对准")

        if self.phase == "CAPTURE" and dt >= CAPTURE_DURATION:
            self.capture_end = dict(t_s=elapsed, Theta_s=g.clock, F_m=g.resource)
            self.phase, self.phase_start = "HOLD", elapsed
        if self.phase == "HOLD" and g.usable:
            lead_offset = abs(g.y) - self.speed_ref*math.sin(abs(g.psi))*ALIGN_LOOKAHEAD
            if lead_offset <= MIN_GATE_Y:
                self.begin_align(g, elapsed, "预判逼近门轴，提前转入闭环对准")
        if self.phase in ("CAPTURE", "HOLD"):
            if g.usable:
                if self.phase == "CAPTURE":
                    u = capture_input(self.target_time-g.clock, self.capture_error, dt)
                else:
                    u = holding_input(g, self.target_time, self.speed_ref)
                omega = gate_rate(g, self.speed_ref, u)
                if abs(omega) <= GATE_STEERING_LIMIT:
                    return self.advance(omega)
                reason = "门场要求的角速率超过限值，转入闭环对准"
            else:
                reason = "接近门轴或门场余量不足，转入闭环对准"
            self.begin_align(g, elapsed, reason)

        return self.advance(self.align_command(g.y, g.psi, elapsed, yaw_rate))

    def advance(self, omega):
        self.last_omega = omega
        self.peak_omega = max(self.peak_omega, abs(omega))
        return SPEED, omega

    def step(self, pose, scan, t, *, scan_pose=None, yaw_rate=None):
        if self.phase in ("DONE", "ABORT"):
            return 0.0, 0.0
        if self.start_stamp is None:
            self.start_stamp = pose.stamp
        elapsed = pose.stamp-self.start_stamp
        previous, self.previous_pose = self.previous_pose, pose
        self.last_pose = self.event_pose(pose, elapsed)
        self.min_gap = min(self.min_gap, box_gap(pose))
        if t > TRIAL_TIMEOUT:
            return self.finish("ABORT", "试验超时")
        if scan.stop_points >= 3:
            return self.finish("ABORT", "近距停车区检测到障碍")
        if box_gap(pose, BOX_PLACEMENT_PAD) < GAP_STOP:
            return self.finish("ABORT", "车身与箱体的估算净空低于门限")

        if self.phase == "POST_CROSS":
            self.gate_state = GateState.evaluate(
                *gate_coordinates(pose, self.config), elapsed, self.speed_ref)
            if elapsed-self.crossing["t_s"] >= COAST_DURATION:
                return self.finish("DONE", "已过门并恒速续行 1 s")
            return self.advance(0.0)
        if self.gate_entry is not None:
            bypass_omega = None
            if self.phase == "HANDOVER":
                bypass_omega = steering(pose, path_at(pose.x, self.shift_start_x), SPEED)
            return self.terminal_step(pose, previous, elapsed, bypass_omega, yaw_rate=yaw_rate)
        if t > 32.0:
            return self.finish("ABORT", "绕行超时，车尾仍未达到接入净空")
        if gate_coordinates(pose, self.config)[0] <= 0.0:
            return self.finish("ABORT", "接入前已到达门线，请复核门的位置和朝向")
        self.remember_speed(pose)

        if self.phase == "APPROACH":
            if pose.x > LATEST_TRIGGER_X:
                return self.finish("ABORT", f"到达最晚起绕位置仍未确认箱面，当前窗口 {scan.front_points} 点")
            if scan_pose is not None:
                self.observe_scan(scan)
            if scan_pose is not None and self.hit_streak >= 2:
                returns = box_face_returns(scan_pose, scan, self.config.lidar_left_offset_m)
                face_x = statistics.median(x for x, _ in returns) if len(returns) >= 5 else None
                if scan.front_x is None or scan.front_x < 0.95:
                    return self.finish("ABORT", "首次确认时距离不足，停车")
                if face_x is None:
                    return self.finish("ABORT", f"已触发雷达，预设箱面附近仅匹配到 {len(returns)} 点")
                if abs(face_x+BOX_HALF) > 0.06:
                    return self.finish("ABORT", f"实测箱面与摆位相差 {face_x+BOX_HALF:+.3f} m")
                self.phase = "AVOID"
                self.shift_start_x = pose.x
                self.trigger = dict(self.last_pose, scan_stamp_s=scan.stamp,
                                    lidar_distance_m=scan.front_x, scan_points=scan.front_points,
                                    scan_pose_x_m=scan_pose.x+self.config.box_x_m,
                                    box_face_x_m=face_x+self.config.box_x_m)

        path = path_at(pose.x, self.shift_start_x)
        omega = smoothstep(t/0.75) * steering(pose, path, SPEED, path_start=self.shift_start_x)
        if self.phase == "AVOID" and rear_gap(pose) >= self.config.rear_clearance_m:
            self.begin_gate(pose, elapsed, omega)
            return self.terminal_step(pose, previous, elapsed, omega, yaw_rate=yaw_rate)

        lateral_error = pose.y - path[0]
        path_heading_error = math.degrees(wrap(pose.yaw - math.atan(path[1])))
        if abs(lateral_error) > 0.14:
            return self.finish("ABORT", f"横向跟踪误差 {100*lateral_error:+.2f} cm 超过 14 cm 门限")
        if abs(path_heading_error) > 28.0:
            return self.finish("ABORT", f"路径航向误差 {path_heading_error:+.2f} deg 超过 28 deg 门限")

        return self.advance(omega)


class SensorInput:
    def __init__(self, ros, c, pose_type, scan_type):
        self.ros, self.c = ros, c
        self.lock = threading.Lock()
        self.pose = self.scan = None
        self.pose_history = deque(maxlen=200)
        self.pose_stamp_source = None
        self.last_pose_input = (None, "")
        self.last_scan_input = (None, "")
        self.subscriptions = (
            ros.Subscriber(c.pose_topic, pose_type, self.on_pose, queue_size=1),
            ros.Subscriber(c.scan_topic, scan_type, self.on_scan, queue_size=1),
        )

    def on_pose(self, msg):
        q = msg.pose.orientation
        n = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w
        x, y = msg.pose.position.x, msg.pose.position.y
        ros_now, recv = self.ros.get_time(), time.monotonic()
        stamp = msg.header.stamp.to_sec()
        with self.lock:
            if not all(map(math.isfinite, (x, y, n))) or n <= 1e-12:
                self.last_pose_input = recv, "位置或四元数无效"
                return
            if self.pose_stamp_source is None:
                self.pose_stamp_source = "header" if stamp > 0.0 and -0.05 <= ros_now-stamp < 1.0 else "receive"
            if self.pose_stamp_source == "receive":
                stamp = ros_now
            if not math.isfinite(stamp) or stamp <= 0.0 or stamp-ros_now > 0.05:
                self.last_pose_input = recv, "时间戳无效"
                return
            if self.pose is not None and stamp <= self.pose.stamp:
                self.last_pose_input = recv, "时间戳未递增"
                return
            raw_yaw = math.atan2(2.0*(q.w*q.z+q.x*q.y), n-2.0*(q.y*q.y+q.z*q.z))
            yaw = wrap(raw_yaw + math.radians(self.c.mocap_yaw_offset_deg))
            self.pose = Pose(x-self.c.box_x_m, y-self.c.box_y_m, yaw, stamp, recv)
            self.pose_history.append(self.pose)
            self.last_pose_input = recv, ""

    def pose_at(self, stamp):
        with self.lock:
            following = None
            for preceding in reversed(self.pose_history):
                if preceding.stamp == stamp:
                    return preceding
                if preceding.stamp < stamp:
                    break
                following = preceding
            else:
                return None
        if following is None or following.stamp - preceding.stamp > POSE_MAX_AGE:
            return None
        fraction = (stamp-preceding.stamp)/(following.stamp-preceding.stamp)
        return Pose(
            preceding.x + fraction*(following.x-preceding.x),
            preceding.y + fraction*(following.y-preceding.y),
            wrap(preceding.yaw + fraction*wrap(following.yaw-preceding.yaw)),
            stamp,
            preceding.rx + fraction*(following.rx-preceding.rx),
        )

    def on_scan(self, msg):
        now = time.monotonic()
        stamp = msg.header.stamp.to_sec()
        age = self.ros.get_time()-stamp
        rejection = ""
        scan = None
        if msg.header.frame_id.lstrip("/") != "laser":
            rejection = f"frame_id={msg.header.frame_id!r}"
        elif not 0.0 <= age <= SCAN_TRIGGER_MAX_AGE:
            rejection = f"收到时帧龄 {age:.3f} s"
        elif (not all(map(math.isfinite, (msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)))
              or msg.angle_increment == 0.0 or not 0.0 <= msg.range_min < msg.range_max):
            rejection = "扫描角度或量程无效"
        else:
            scan = scan_from_ranges(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
                                    msg.range_max, msg.header.seq, stamp, now, self.c.lidar_left_offset_m)
            if not scan.points:
                rejection = "没有有效量程点"
        with self.lock:
            if not rejection:
                if self.scan is None or scan.stamp > self.scan.stamp:
                    self.scan = scan
                else:
                    rejection = "扫描时间戳未递增"
            self.last_scan_input = now, rejection

    def describe_pose_timeout(self, pose, now, ros_now):
        header_age = ros_now-pose.stamp
        receive_age = now-pose.rx
        with self.lock:
            last_input, rejection = self.last_pose_input
        detail = (f"动捕位姿超时，位姿年龄 {max(header_age, receive_age):.3f} s"
                  f"，帧龄 {header_age:.3f} s，接收后 {receive_age:.3f} s")
        if last_input is not None:
            detail += f"，最近一次位姿回调距今 {max(0.0, now-last_input):.3f} s"
        if rejection:
            detail += f"，拒收原因为{rejection}"
        return detail

    def get(self, *, box_confirmed=False, pose_max_age=POSE_MAX_AGE):
        with self.lock:
            pose, scan = self.pose, self.scan
            last_input, rejection = self.last_scan_input
        now, ros_now = time.monotonic(), self.ros.get_time()
        if pose is None:
            return pose, scan, "尚无有效动捕位姿"
        pose_age = max(now-pose.rx, ros_now-pose.stamp)
        if pose_age > pose_max_age:
            return pose, scan, self.describe_pose_timeout(pose, now, ros_now)
        # Tracking the static box uses motion capture. The scan guard still
        # limits the wait for a new valid frame and checks the frame clock.
        scan_max_age = SCAN_TRACK_MAX_AGE if box_confirmed else SCAN_MAX_AGE
        if scan is None or not 0.0 <= ros_now-scan.stamp <= scan_max_age or now-scan.rx > SCAN_MAX_RX_GAP:
            detail = "尚无有效雷达扫描" if scan is None else (
                f"雷达扫描超时，帧龄 {ros_now-scan.stamp:.3f} s，接收后 {now-scan.rx:.3f} s")
            if last_input is not None:
                detail += f"，最近一次 /scan 回调距今 {now-last_input:.3f} s"
            if rejection:
                detail += f"，拒收原因为{rejection}"
            return pose, scan, detail
        return pose, scan, ""


class VelocityOutput:
    def __init__(self, ros, topic, twist_type):
        self.ros, self.twist_type = ros, twist_type
        self.publisher = ros.Publisher(topic, twist_type, queue_size=1)
        self.lock = threading.Lock()
        self.stopped = False
        ros.on_shutdown(self.stop)

    def send(self, v, omega):
        with self.lock:
            if not self.stopped and not self.ros.is_shutdown():
                command = self.twist_type()
                command.linear.x, command.linear.y, command.angular.z = v, 0.0, omega
                self.publisher.publish(command)

    def stop(self):
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
            for _ in range(4):
                try:
                    self.publisher.publish(self.twist_type())
                except self.ros.ROSException:
                    break
                time.sleep(LOOP_PERIOD)


def wait_for_data(ros, sensors):
    deadline = time.monotonic() + 6.0
    issue = "等待传感器"
    while not ros.is_shutdown() and time.monotonic() < deadline:
        pose, scan, issue = sensors.get()
        if not issue:
            return pose, scan
        time.sleep(LOOP_PERIOD)
    raise RuntimeError(issue or "节点已退出")


def drive_trial(ros, c, sensors, output):
    folder = Path(c.log_dir).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    tag = datetime.now().strftime("LIDAR_GATE_%Y%m%d_%H%M%S_%f")
    csv_file, json_file = folder/(tag+".csv"), folder/(tag+"_summary.json")
    run = GateRun(c)
    late_scan_cycles = 0
    previously_late_scan = False
    pose_bridge_cycles = 0
    pose_bridge_peak_age = 0.0
    pose_bridge_since = None
    header = (
        "t_s", "phase", "pose_stamp_s", "x_m", "y_m", "yaw_deg", "ref_y_m", "scan_stamp_s",
        "scan_seq", "scan_age_s", "front_points", "front_distance_m", "stop_points",
        "box_gap_lower_bound_m", "v_cmd_mps", "omega_cmd_rad_s",
        "pose_age_s", "scan_rx_age_s", "sensor_issue", "scan_pose_x_m", "late_scan_tracking",
        "pose_elapsed_s", "rear_gap_m", "gate_x_m", "gate_y_m", "gate_psi_deg",
        "Theta_s", "F_m", "target_time_s",
        "pose_header_age_s", "pose_rx_age_s", "pose_predicted", "measured_yaw_rate_rad_s",
        "predicted_x_m", "predicted_y_m", "predicted_yaw_deg",
        "requested_time_s", "time_decision", "nominal_time_at_decision_s",
    )
    with csv_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        begun = time.monotonic()
        if c.target_time_s > 0.0:
            ros.loginfo("起步请求过门时刻 %.3f s（从本次起步计时）", c.target_time_s)
        else:
            ros.loginfo("起步采用自动选时模式")
        ros.loginfo("APPROACH 恒速 %.2f m/s，等待 %.2f m 窗口内两帧雷达命中",
                    SPEED, FRONT_WINDOW_MAX)
        try:
            while not ros.is_shutdown() and run.phase not in ("ABORT", "DONE"):
                now = time.monotonic()
                if not output.publisher.get_num_connections():
                    run.finish("ABORT", "底盘速度订阅连接断开")
                    break
                previous = run.phase
                box_confirmed = run.trigger is not None
                aligning = previous == "ALIGN"
                pose_limit = POSE_BRIDGE_MAX_AGE if aligning else POSE_MAX_AGE
                pose, scan, issue = sensors.get(box_confirmed=box_confirmed, pose_max_age=pose_limit)
                t = now-begun
                ros_now = ros.get_time()
                pose_header_age = ros_now-pose.stamp
                pose_rx_age = max(0.0, now-pose.rx)
                pose_age = max(pose_header_age, pose_rx_age)
                scan_age = ros_now-scan.stamp
                scan_rx_age = max(0.0, now-scan.rx)
                scan_pose = None
                prediction = None
                yaw_rate = None
                if not issue and run.gate_entry and previous != "POST_CROSS":
                    earlier = sensors.pose_at(pose.stamp-POSE_YAW_WINDOW)
                    yaw_rate = measured_yaw_rate(pose, earlier)
                if not issue and aligning and pose_age > POSE_BRIDGE_START_AGE:
                    gap_age = pose_age if pose_bridge_since is None else now-pose_bridge_since
                    bridge_expired = max(pose_age, gap_age) > POSE_BRIDGE_MAX_AGE
                    if scan.stop_points >= 3:
                        issue = "近距停车区检测到障碍"
                    elif t > TRIAL_TIMEOUT:
                        issue = "试验超时"
                    elif (not bridge_expired and 0.0 <= scan_age <= SCAN_FRESH_AGE
                          and scan_rx_age <= SCAN_FRESH_RX_GAP):
                        prediction = run.alignment_prediction(pose, yaw_rate, pose_age)
                    if not issue and prediction is None and (bridge_expired or pose_age > POSE_MAX_AGE):
                        issue = sensors.describe_pose_timeout(pose, now, ros_now) + "，短时外推条件未满足或已到期限"
                if issue:
                    v, omega = run.finish("ABORT", issue)
                elif prediction is not None:
                    if pose_bridge_since is None:
                        pose_bridge_since = now-pose_age
                        ros.loginfo("POSE_BRIDGE %.2f s，位姿年龄 %.3f s", t, pose_age)
                    pose_bridge_cycles += 1
                    pose_bridge_peak_age = max(pose_bridge_peak_age, pose_age)
                    _, y, psi = gate_coordinates(prediction, c)
                    v, omega = run.advance(run.align_command(y, psi, prediction.stamp-run.start_stamp, yaw_rate))
                else:
                    if pose_bridge_since is not None and pose_age <= POSE_BRIDGE_START_AGE:
                        ros.loginfo("POSE_RESUME %.2f s，位姿恢复，估计收帧间隔 %.3f s",
                                    t, now-pose_bridge_since)
                        pose_bridge_since = None
                    if (run.phase == "APPROACH" and pose_age <= POSE_FRESH_AGE
                            and 0.0 <= scan_age <= SCAN_TRIGGER_MAX_AGE):
                        scan_pose = sensors.pose_at(scan.stamp)
                    v, omega = run.step(pose, scan, t, scan_pose=scan_pose, yaw_rate=yaw_rate)
                output.send(v, omega)
                late_scan_tracking = box_confirmed and scan_age > SCAN_MAX_AGE and v > 0.0
                if late_scan_tracking:
                    late_scan_cycles += 1
                    if not previously_late_scan:
                        ros.loginfo("SCAN_DELAY %.2f s，帧龄 %.3f s，接收后 %.3f s，动捕跟踪 %.2f m/s",
                                    t, scan_age, scan_rx_age, v)
                previously_late_scan = late_scan_tracking
                g = run.gate_state
                plan = run.time_plan
                writer.writerow((
                    t, run.phase, pose.stamp, pose.x+c.box_x_m, pose.y+c.box_y_m,
                    math.degrees(pose.yaw),
                    path_at(pose.x, run.shift_start_x)[0]+c.box_y_m if not run.gate_entry else None,
                    scan.stamp, scan.seq, scan_age, scan.front_points, scan.front_x,
                    scan.stop_points, box_gap(pose), v, omega,
                    pose_age, scan_rx_age, issue, None if scan_pose is None else scan_pose.x+c.box_x_m,
                    int(late_scan_tracking),
                    None if run.start_stamp is None else pose.stamp-run.start_stamp,
                    rear_gap(pose), *(
                        (g.x, g.y, math.degrees(g.psi), g.clock, g.resource) if g else (None,)*5
                    ), run.target_time,
                    pose_header_age, pose_rx_age, int(prediction is not None), yaw_rate, *(
                        (prediction.x+c.box_x_m, prediction.y+c.box_y_m, math.degrees(prediction.yaw))
                        if prediction is not None else (None,)*3
                    ),
                    c.target_time_s or None, plan["decision"] if plan else None,
                    plan["nominal_time_s"] if plan else None,
                ))
                if run.phase != previous:
                    ros.loginfo("%s at %.2f s, x=%.3f m, y=%.3f m",
                                run.phase, t, pose.x+c.box_x_m, pose.y+c.box_y_m)
                    if run.gate_entry and previous == "AVOID":
                        ros.loginfo("穿门已接入，车尾净空 %.3f m，参考速度 %.3f m/s",
                                    run.gate_entry["rear_gap_m"], run.speed_ref)
                    if plan and previous in ("HANDOVER", "AVOID"):
                        requested = (f"{plan['requested_time_s']:.3f} s"
                                     if plan["requested_time_s"] is not None else "自动")
                        ros.loginfo("过门参考时刻 %.3f s [%s]，原请求 %s，判定时名义 %.3f s。%s",
                                    plan["adopted_time_s"], plan["decision"], requested,
                                    plan["nominal_time_s"], plan["reason"])
                    if run.phase == "ALIGN":
                        ros.loginfo("%s", run.align_reason)
                    stream.flush()
                time.sleep(max(0.0, LOOP_PERIOD-(time.monotonic()-now)))
            if run.phase not in ("DONE", "ABORT"):
                run.finish("ABORT", "手动中止")
        except (KeyboardInterrupt, ros.ROSInterruptException):
            run.finish("ABORT", "手动中止")
        except Exception as exc:
            run.finish("ABORT", str(exc))
            ros.logerr("试验异常 %s", exc)
        finally:
            output.stop()
    closest = run.min_gap if math.isfinite(run.min_gap) else None
    summary = {
        "result": run.phase, "reason": run.reason, "configuration": asdict(c),
        "pose_stamp_source": sensors.pose_stamp_source,
        "late_scan_tracking_cycles": late_scan_cycles,
        "pose_bridge_cycles": pose_bridge_cycles, "pose_bridge_peak_age_s": pose_bridge_peak_age,
        "trigger": run.trigger, "gate_entry": run.gate_entry, "last_pose": run.last_pose,
        "crossing": run.crossing, "capture_end": run.capture_end,
        "gate_speed_reference_mps": run.speed_ref, "accepted_gate_time_s": run.target_time,
        "time_decision": run.time_plan["decision"] if run.time_plan else None,
        "time_plan": run.time_plan, "align_reason": run.align_reason,
        "gate_errors_within_tolerance": run.crossing is not None and all(
            run.crossing[k] for k in ("time_ok", "lateral_ok", "heading_ok")),
        "gate_tolerances": {
            "time_s": TIME_TOLERANCE, "lateral_m": LATERAL_TOLERANCE,
            "heading_deg": HEADING_TOLERANCE_DEG,
        },
        "steering_gains": {
            "lateral_per_m": LATERAL_GAIN, "heading_per_s": HEADING_GAIN,
            "curvature_preview_s": CURVATURE_PREVIEW_S,
        },
        "min_box_gap_lower_bound_m": closest,
        "peak_abs_omega_cmd_rad_s": run.peak_omega, "csv": str(csv_file),
    }
    json_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    ros.loginfo("%s %s", run.phase, run.reason)
    if run.trigger:
        ros.loginfo("触发 %.2f s，雷达前向距离 %.3f m", run.trigger["t_s"], run.trigger["lidar_distance_m"])
    if run.gate_entry:
        e = run.gate_entry
        ros.loginfo("接入 %.2f s，位姿 (%.3f, %.3f) m / %.2f deg，保守车尾净空 %.3f m",
                    e["t_s"], e["x_m"], e["y_m"], e["yaw_deg"], e["rear_gap_m"])
    if run.crossing:
        e = run.crossing
        ros.loginfo("过门 %.3f s，横向误差 %+.3f m [%s]，航向误差 %+.2f deg [%s]",
                    e["t_s"], e["lateral_error_m"], "通过" if e["lateral_ok"] else "超差",
                    e["heading_error_deg"], "通过" if e["heading_ok"] else "超差")
        if e["time_error_s"] is not None:
            ros.loginfo("相对采用时刻 %.3f s 的时间误差 %+.3f s [%s]",
                        run.target_time, e["time_error_s"], "通过" if e["time_ok"] else "超差")
        if e["requested_time_error_s"] is not None:
            ros.loginfo("相对原请求 %.3f s 的时间误差 %+.3f s",
                        c.target_time_s, e["requested_time_error_s"])
    if closest is not None:
        ros.loginfo("最小净空下界 %.3f m，角速度峰值 %.3f rad/s", closest, run.peak_omega)
    ros.loginfo("CSV %s", csv_file)
    ros.loginfo("JSON %s", json_file)
    return 0 if run.phase == "DONE" else 1


def main():
    import rosgraph
    import rospy
    from geometry_msgs.msg import PoseStamped, Twist
    from sensor_msgs.msg import LaserScan

    rospy.init_node("mec_lidar_gate", anonymous=True)
    output = None
    try:
        c = Config.from_ros(rospy)
        if not c.drive:
            rospy.loginfo("已禁用行驶（_drive:=false）")
            return 0
        inputs = SensorInput(rospy, c, PoseStamped, LaserScan)
        rospy.loginfo("参考摆位车中心 (%.2f, %.2f) m 航向 0 deg，纸箱中心 (%.2f, %.2f) m",
                      c.box_x_m+START_X, c.box_y_m, c.box_x_m, c.box_y_m)
        rospy.loginfo("虚拟门中心 (%.2f, %.2f) m，过门方向 %.1f deg，保守车尾净空阈值 %.2f m",
                      c.gate_x_m, c.gate_y_m, c.gate_yaw_deg, c.rear_clearance_m)

        command_topic = rospy.resolve_name(c.command_topic)
        publishers = dict(rosgraph.Master(rospy.get_name()).getSystemState()[0])
        if publishers.get(command_topic):
            raise RuntimeError(f"{command_topic} 已有速度发布者 {publishers[command_topic]}")
        output = VelocityOutput(rospy, command_topic, Twist)
        deadline = time.monotonic()+2.0
        while not output.publisher.get_num_connections() and time.monotonic() < deadline and not rospy.is_shutdown():
            time.sleep(LOOP_PERIOD)
        if not output.publisher.get_num_connections():
            raise RuntimeError(f"{command_topic} 没有底盘订阅者")
        pose, _ = wait_for_data(rospy, inputs)
        rospy.loginfo("实测车中心 (%.3f, %.3f) m，航向 %.2f deg",
                      c.box_x_m+pose.x, c.box_y_m+pose.y, math.degrees(pose.yaw))
        return drive_trial(rospy, c, inputs, output)
    except (ValueError, RuntimeError, OSError, rospy.ROSException) as exc:
        rospy.logerr("ABORT %s", exc)
        return 1
    finally:
        if output is not None:
            output.stop()


if __name__ == "__main__":
    raise SystemExit(main())

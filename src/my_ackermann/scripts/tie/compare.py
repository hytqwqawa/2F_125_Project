#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本文方法 / 共同恒速对比实验 v1.0（ROS 1，Python 3，单文件）。

保存为 test1.py 后，先做一次无扰动预试验：
    python3 test1.py _case_id:=CMP_P_N_pilot01 _inject_disturbance:=false _odom_stamp_mode:=receipt
扰动预试验（其余设置相同）：
    python3 test1.py _case_id:=CMP_P_D_pilot01 _inject_disturbance:=true _odom_stamp_mode:=receipt
只检查参数、预算和初始匹配，不连接 ROS、不发送命令：
    python3 test1.py --offline-check

固定任务：中心起点 (2,1.5) m，初始航向 -90 deg，门 (-1.5,1.5) m，
门法向 135 deg，T=20 s，v_const=0.23 m/s，S0=v_const*T=4.60 m。
摆车约 (2,2) m、-90 deg、静止。预加速在计时之外；中心过起始线插值为 t=0。
起点接受阈值：横向 0.02 m、航向 2 deg、速度 0.02 m/s。
所有 DEFAULTS 可用同名 ROS 私有参数覆盖；只用 _v_const 设置恒速。

来源与修改标记：
[RETAINED SOURCE] 用户 itacg_disturbance(1).py 的半角制导、Kf=2.1、n=1.5、
tau=0.16、Recovery、35 deg/s 前置角导数限幅、alpha_sigma_dot=0.2、
alpha_omega=0.1；itacg_uncertainty_startline_y15_v2(1).py 为同一方法的过线版本。
可靠 IO/时钟与原始数据记录复用本会话已验证的 experiment1-v2.3 框架。
[CMP-M1] 恒速且固定 S0=v*T，不重新选择距离预算、不混入执行增益失配。
[CMP-M2] 起点/终点均检测真实正向过线；保留插值质量检查，不以 R<5 cm 完成。
[CMP-M3] 原 0.4--0.6 m 提前锁定改为必要的近端保护：默认 R<=0.12 m 或 t>=T。
保护跟踪固定门航向、只触发一次、不重置角速度滤波状态；全过程留痕。
[CMP-M4] 过线后恒速沿门方向驶出 0.30 m，再受控制动、确认停车并记录 1 s。
[CMP-M5] 记录半角/Recovery/前置角滤波/跟踪/角速度滤波/扰动/限速/限幅全链。
共同输出链：omega_nominal(保留方法内 EMA) + disturbance -> slew -> saturation。
扰动为 +0.5 rad/s，5<=task_time<6 s。以后各基线应使用同一外部输出链。
[CMP-M6] odom 默认按接收时间，保留原始头时间；动捕过线计时不变。
[CMP-M7] 独立原始动捕/odom/命令日志；自动保存准确限定 [0,tf] 的指标及压缩包。
[CMP-M8] 门宽/尺寸默认未启用，不编造实车净空。需实测后设置
_clearance_enabled:=true _gate_width:=... _vehicle_half_length:=... _vehicle_half_width:=...
安全裕度 _lateral_margin 默认 0.02 m。尺寸只用于诊断，不改变制导/过线判定。

日志：~/itacg_comparison_runs/独立目录及同名 .zip。请返回 zip。
包含 telemetry.csv、pose_raw.csv、odom_raw.csv、commands.csv、events.jsonl、
metadata.json、summary.json、controller_used.py。无图、无视频、无 rosbag。
NaN/null 表示未定义/未计算。速度/角速度 odom 反馈并非自动视为独立真值。
有限差分残差仅为观测估计；Recovery 分项预算仅覆盖 guidance_valid=1 的区间，
保护及过线后阶段均单独标明，不能把该积分解释为关闭 Recovery 后的反事实误差。
动捕原点默认就是车体中心；否则必须设置 mocap_center_offset_x/y 与 yaw_offset。
--offline-check 只核对参数；离线仿真不替代实车预试验。
"""

import csv
import hashlib
import json
import math
import os
import sys
import threading
import time
import zipfile
from collections import deque
from datetime import datetime


VERSION = "proposed-comparison-v1.0"
NAN = float("nan")

# [MODIFIED M1/M3/M9] 可直接改这里；ROS 私有参数优先。
# [CMP-M1/M3/M4/M5/M8] 共同恒速设置；尺寸默认未测定。
DEFAULTS = {'case_id': 'CMP_P_N_pilot01',
 'control_hz': 50.0,
 'start_x': 2.0,
 'start_y': 1.5,
 'start_yaw_deg': -90.0,
 'target_x': -1.5,
 'target_y': 1.5,
 'gate_yaw_deg': 135.0,
 'desired_impact_time': 20.0,
 'v_min': 0.05,
 'v_max': 0.5,
 'a_f': 0.5,
 'a_b': 0.5,
 'Delta_L_max': 5.0,
 'chi_min': 0.1,
 'eta_min': 0.1,
 'eta_max': 0.6,
 'sigma_sat_deg': 120.0,
 'K_f': 2.1,
 'n': 1.5,
 'tau': 0.16,
 'gain_policy': 'bounded',
 'K_min': 2.05,
 'K_max': 8.0,
 'a_gain': 1.0,
 'lambda_corr_gain': 0.35,
 'sigma_lambda_max_deg': 10.0,
 'chi_recovery_th': 0.05,
 'lambda_recovery_th_deg': 2.0,
 'lambda_recovery_band_deg': 8.0,
 'recovery_fade_distance': 0.8,
 'R_half_min': 0.05,
 'lambda_half_min': 0.01,
 'R_corr_min': 0.15,
 'v_corr_min': 0.08,
 'R_los_min': 0.18,
 'sigma_dot_limit_deg': 35.0,
 'sigma_dot_filter_alpha': 0.2,
 'omega_filter_alpha': 0.1,
 'max_angular': 3.0,
 'max_yaw_accel': 2.0,
 'terminal_heading_gain': 1.0,
 'terminal_omega_filter_alpha': 0.30,   # [ADDED] 单独设置末段角速度滤波系数
 'runup_heading_gain': 1.2,
 'start_lateral_tolerance': 0.02,
 'start_heading_tolerance_deg': 2.0,
 'start_speed_tolerance': 0.02,
 'start_speed_settle': 0.15,
 'runup_distance_margin': 0.02,
 'initial_stopped_speed': 0.03,
 'runup_timeout': 8.0,
 'gate_width': 0.0,
 'vehicle_half_length': 0.0,
 'vehicle_half_width': 0.0,
 'lateral_margin': 0.02,
 'rear_clearance_extra': 0.05,
 'rear_clearance_hold': 0.1,
 'stop_speed_tolerance': 0.02,
 'stop_confirm_hold': 0.3,
 'stop_position_tolerance': 0.01,
 'stop_heading_tolerance_deg': 2.0,
 'post_stop_record': 1.0,
 'brake_timeout': 3.0,
 'task_overtime': 5.0,
 'wait_feedback_timeout': 10.0,
 'feedback_timeout': 0.3,
 'max_control_gap': 0.2,
 'max_event_interpolation_gap': 0.12,
 'max_pose_odom_skew': 0.1,
 'use_header_stamps': True,
 'odom_stamp_mode': 'receipt',
 'mocap_center_offset_x': 0.0,
 'mocap_center_offset_y': 0.0,
 'mocap_yaw_offset_deg': 0.0,
 'odom_center_offset_x': 0.0,
 'odom_center_offset_y': 0.0,
 'pose_topic': '/vrpn_client_node/car1/pose',
 'odom_topic': '/car1/odom',
 'cmd_topic': '/car1/cmd_vel',
 'telemetry_prefix': '/itacg',
 'log_dir': '~/itacg_comparison_runs',
 'flush_interval': 0.5,
 'method': 'Proposed',
 'v_const': 0.23,
 'terminal_guard_R': 0.12,
 'post_cross_distance': 0.3,
 'post_cross_timeout': 3.0,
 'runup_ramp_duration': 0.5,
 'clearance_enabled': False,
 'inject_disturbance': False,
 'dist_start_time': 5.0,
 'dist_duration': 1.0,
 'dist_omega_val': 0.5,
 'recovery_event_threshold': 0.01}


def wrap(x):
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def clip(x, lower, upper):
    return max(lower, min(upper, x))


def finite(*values):
    return all(math.isfinite(float(v)) for v in values)


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def interpolate_pose(a, b, fraction):
    f = clip(fraction, 0.0, 1.0)
    out = {key: a[key] + f * (b[key] - a[key])
           for key in ("stamp", "x", "y", "speed")}
    out["yaw"] = wrap(a["yaw"] + f * wrap(b["yaw"] - a["yaw"]))
    out["odom_stamp"] = a.get("odom_stamp", NAN) + f * (
        b.get("odom_stamp", NAN) - a.get("odom_stamp", NAN))
    return out


class GuidanceCore:
    """纯计算核心；没有 ROS/文件副作用，便于离线检查实际状态机。"""

    def __init__(self, config=None):
        self.config = dict(DEFAULTS)
        if config:
            self.config.update(config)
        self.__dict__.update(self.config)
        self.cruise_speed = self.terminal_speed = self.v_const
        self.lambda_desired = math.radians(self.gate_yaw_deg)
        self.start_yaw = math.radians(self.start_yaw_deg)
        for name in ("sigma_sat", "sigma_lambda_max", "lambda_recovery_th",
                     "lambda_recovery_band", "sigma_dot_limit"):
            setattr(self, name, math.radians(self.config[name + "_deg"]))
        self.validate_config()
        self.state = "WAIT_READY"
        self.t0 = None
        self.plan = None
        self.previous_pose = None
        self.last_pose_stamp = None
        self.last_now = None
        self.boot_time = None
        self.state_time = None
        self.runup_time = None
        self.speed_ready_since = None
        self.clear_since = None
        self.stop_since = None
        self.stop_pose = None
        self.last_v_cmd = 0.0
        self.last_cmd_omega = 0.0
        self.filtered_omega = 0.0
        self.filtered_sigma_dot = 0.0
        self.filtered_sigma_d = 0.0
        self.brake_initial_v = 0.0
        self.brake_initial_omega = 0.0
        self.events = []
        self.first_contact = None
        self.first_crossing = None
        self.last_rear_clear = None
        self.terminal_snapshot = None
        self.terminal_reason = ""
        self.stop_reason = ""
        self.aborted = False
        self.stop_confirmed = False
        self.min_sampled_clearance = float("inf")
        self.min_sampled_normal_speed = float("inf")
        self.source_time_issue = False
        # [MODIFIED V2.1] 异常停车绕过所有滤波/限速；事件质量单独保存。
        self.force_zero = False
        self.invalid_event_count = 0
        self.terminal_activation_stamp = None
        self.initial_readiness_result = None
        self.recovery_active = False
        self.recovery_activation_count = 0

    def validate_config(self):
        positive = ("control_hz", "desired_impact_time", "v_min", "v_max", "a_f", "a_b",
                    "tau", "chi_recovery_th", "R_half_min", "lambda_half_min",
                    "R_corr_min", "v_corr_min", "R_los_min", "recovery_fade_distance",
                    "feedback_timeout", "max_control_gap", "brake_timeout",
                    "task_overtime", "max_angular", "max_yaw_accel", "runup_timeout",
                    "flush_interval", "sigma_dot_limit", "max_event_interpolation_gap",
                    "max_pose_odom_skew", "a_gain", "lambda_corr_gain", "K_min", "K_max")
        for name in positive:
            if not finite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError("参数必须为正: " + name)
        for key, value in self.config.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError("参数不是有限数: " + key)
        if not self.v_min <= self.cruise_speed <= self.v_max or not self.v_min <= self.terminal_speed <= self.v_max:
            raise ValueError("初始/终端速度不在速度限值内")
        if not 0 < self.sigma_lambda_max < math.pi / 2 or self.lambda_recovery_band <= 0:
            raise ValueError("Recovery 角度参数无效")
        # [MODIFIED] 同时检查新增的末段滤波系数
        if not all(0 < alpha <= 1 for alpha in (
                self.sigma_dot_filter_alpha,
                self.omega_filter_alpha,
                self.terminal_omega_filter_alpha)):
            raise ValueError("EMA 系数应在 (0,1] 内")
        if self.n < 1 or self.K_f <= 0 or not 0 < self.sigma_sat < math.pi:
            raise ValueError("增益或初始预算角度参数无效")
        if self.gain_policy not in ("legacy", "bounded"):
            raise ValueError("gain_policy 应为 legacy 或 bounded")
        # [ADDED V2.2] 启动前拒绝拼写错误，避免悄悄换用另一种时钟。
        if self.odom_stamp_mode not in ("receipt", "header"):
            raise ValueError("odom_stamp_mode 应为 receipt 或 header")
        if not 2 < self.K_min < self.K_max:
            raise ValueError("投影范围需满足 2<K_min<K_max")
        if self.gain_policy=="bounded" and not self.K_min <= self.K_f < min(3.0,self.K_max):
            raise ValueError("bounded 模式需满足 K_min<=K_f<min(3,K_max)")
        # [CMP-M8] 未测尺寸时不作净空结论；不会阻止正常点过门实验。
        if self.clearance_enabled:
            if min(self.gate_width, self.vehicle_half_length, self.vehicle_half_width) <= 0:
                raise ValueError("启用净空诊断前需填写实测门宽/车体半长/半宽")
            if self.gate_width <= 2*(self.vehicle_half_width+self.lateral_margin):
                raise ValueError("门宽不足以容纳正向车体及给定裕度")
        for name in ("v_const", "terminal_guard_R", "post_cross_distance",
                     "post_cross_timeout", "runup_ramp_duration", "dist_duration"):
            if getattr(self, name) <= 0:
                raise ValueError("参数必须为正: "+name)
        if self.runup_ramp_duration < self.v_const/self.a_f-1e-9:
            raise ValueError("预加速斜坡超过 a_f，请增大 runup_ramp_duration")
        if self.dist_start_time < 0 or self.dist_start_time+self.dist_duration > self.desired_impact_time:
            raise ValueError("扰动区间必须在 [0,T] 内")
        if not 0 < self.recovery_event_threshold < 1:
            raise ValueError("Recovery 事件阈值必须在 (0,1) 内")
        for name in ("lateral_margin", "rear_clearance_extra", "rear_clearance_hold",
                     "post_stop_record", "start_speed_settle", "stop_confirm_hold",
                     "start_lateral_tolerance", "start_heading_tolerance_deg",
                     "start_speed_tolerance", "runup_distance_margin"):
            if getattr(self, name) < 0:
                raise ValueError("参数不能为负: " + name)

    def event(self, kind, stamp, **data):
        event = {"event": kind, "stamp": stamp,
                 "time": stamp - self.t0 if self.t0 is not None else NAN,
                 "state": self.state}
        event.update(data)
        self.events.append(event)
        return event

    def transition(self, state, now, reason):
        old = self.state
        self.state, self.state_time = state, now
        self.event("state_change", now, previous_state=old, reason=reason)

    def gate_geometry(self, p):
        dx, dy = self.target_x-p["x"], self.target_y-p["y"]
        cg, sg = math.cos(self.lambda_desired), math.sin(self.lambda_desired)
        epar, eperp = cg*dx+sg*dy, -sg*dx+cg*dy
        psi = wrap(p["yaw"]-self.lambda_desired)
        an = at = margin = front = rear = NAN
        if self.clearance_enabled:
            an = self.vehicle_half_length*abs(math.cos(psi))+self.vehicle_half_width*abs(math.sin(psi))
            at = self.vehicle_half_length*abs(math.sin(psi))+self.vehicle_half_width*abs(math.cos(psi))
            front, rear = epar-an, epar+an
            margin = self.gate_width/2-abs(eperp)-at-self.lateral_margin
        return {"e_parallel": epar, "e_perp": eperp, "e_p": -eperp,
                "psi_rad": psi, "psi_deg": math.degrees(psi),
                "body_normal_half_extent": an, "body_lateral_half_extent": at,
                "front_to_gate": front, "rear_to_gate": rear, "clearance_margin": margin}

    def start_coordinates(self, p):
        dx, dy = p["x"] - self.start_x, p["y"] - self.start_y
        c, s = math.cos(self.start_yaw), math.sin(self.start_yaw)
        return c * dx + s * dy, -s * dx + c * dy

    # [ADDED V2.3] 与 v2.2 相同的四项阈值，逐项列出，便于现场摆车。
    def initial_readiness(self, p):
        behind, lateral = self.start_coordinates(p)
        need = self.v_const*self.runup_ramp_duration/2+self.v_const*self.start_speed_settle+self.runup_distance_margin
        heading_error = wrap(p["yaw"]-self.start_yaw)
        checks = {
            "runup_distance": finite(behind) and behind <= -need,
            "start_lateral": finite(lateral) and abs(lateral) <= self.start_lateral_tolerance,
            "start_heading": finite(heading_error) and abs(heading_error) <= math.radians(self.start_heading_tolerance_deg),
            "initial_speed": finite(p["speed"]) and abs(p["speed"]) <= self.initial_stopped_speed,
        }
        messages = {
            "runup_distance": "助跑距离不足：实测 %.3f m，要求至少 %.3f m" % (-behind, need),
            "start_lateral": "起始横向偏差过大：实测 %.3f m，允许 +/-%.3f m" % (lateral, self.start_lateral_tolerance),
            "start_heading": "起始航向不符：实测 %.2f deg，目标 %.2f deg，允许误差 +/-%.2f deg" %
                             (math.degrees(p["yaw"]), self.start_yaw_deg, self.start_heading_tolerance_deg),
            "initial_speed": "车辆未静止或速度无效：实测 %.3f m/s，允许绝对值不超过 %.3f m/s" %
                             (p["speed"], self.initial_stopped_speed),
        }
        return {
            "ready": all(checks.values()), "checks": checks,
            "failed_checks": [key for key, passed in checks.items() if not passed],
            "messages": [messages[key] for key, passed in checks.items() if not passed],
            "x": p["x"], "y": p["y"], "yaw_deg": math.degrees(p["yaw"]),
            "speed": p["speed"], "runup_distance": -behind, "required_runup_distance": need,
            "start_lateral": lateral, "heading_error_deg": math.degrees(heading_error),
            "lateral_tolerance": self.start_lateral_tolerance,
            "heading_tolerance_deg": self.start_heading_tolerance_deg,
            "stopped_speed_tolerance": self.initial_stopped_speed,
        }

    # [RETAINED] 原纵向预算极值计算和 Dubins 路径筛选方法见文件下方。

    # [CMP-M1] 固定共同恒速预算，筛选只拒绝，不偷偷改 S0 或速度。
    def make_plan(self, p):
        T, v = self.desired_impact_time, self.v_const
        S0 = v*T
        R0 = math.hypot(self.target_x-p["x"], self.target_y-p["y"])
        if R0 < 1e-6:
            raise ValueError("初始参考点与目标重合")
        los = math.atan2(self.target_y-p["y"], self.target_x-p["x"])
        sigma0, lam0 = wrap(p["yaw"]-los), wrap(los-self.lambda_desired)
        smin, smax = self.calc_S_min(v,v,T), self.calc_S_max(v,v,T)
        rho = v/self.max_angular
        lmin = self.dubins_length(p["x"],p["y"],p["yaw"],self.target_x,
                                  self.target_y,self.lambda_desired,rho)
        lower, upper = max(smin,lmin,R0+self.chi_min), min(smax,lmin+self.Delta_L_max)
        if not finite(lower,upper) or not lower-1e-9 <= S0 <= upper+1e-9:
            raise ValueError("固定恒速预算 %.4f m 不在筛选区间 [%.4f,%.4f] m" % (S0,lower,upper))
        chi0 = S0-R0
        signed = R0*lam0/chi0*math.tan(sigma0/2)
        sign_ok = abs(lam0)>1e-10 and abs(sigma0)>1e-10 and signed>0
        legacy = abs(signed)
        Ks = (clip(signed,self.K_min,self.K_max) if sign_ok else self.K_f) if self.gain_policy=="bounded" else legacy
        siginit = 2*math.atan(Ks*chi0/(R0*lam0)) if abs(lam0)>1e-10 else NAN
        return {"budget_policy":"fixed_constant_speed", "S_0":S0, "K_s":Ks,
                "c_coeff":0.0, "v_const":v, "R_0":R0, "chi_0":chi0,
                "sigma_0":sigma0, "lambda_e_0":lam0, "gain_policy":self.gain_policy,
                "K_signed_matching":signed, "K_legacy":legacy,
                "K_projected":abs(Ks-legacy)>1e-10,
                "initial_matching_sign_ok":sign_ok, "sigma_nominal_initial":siginit,
                "initial_matching_error_rad":wrap(sigma0-siginit) if finite(siginit) else NAN,
                "nominal_gain_conditions_met":min(Ks,self.K_f)>2 and 2<self.K_f<3,
                "S_lower":lower,"S_upper":upper,"S_min":smin,"S_max":smax,
                "L_min":lmin,"screening_turn_radius":rho,"eta_S":None,
                "profile_v_min":v,"profile_v_max":v,"profile_a_min":0.0,
                "profile_a_max":0.0,"initial_pose":dict(p)}

    # [CMP-M1] 仅在 [0,T] 是规定距离日程；T 后使用独立保护控制。
    def schedule(self, t):
        sr = self.v_const*max(0.0,self.desired_impact_time-t)
        kt = self.K_f+(self.plan["K_s"]-self.K_f)*max(0.0,1-t/self.desired_impact_time)**self.n
        return self.v_const, sr, kt

    def abort(self, now, reason):
        if self.state == "DONE":
            return
        self.force_zero = True
        if not self.aborted:
            self.aborted = True
            self.event("abort", now, reason=reason)
            self.stop_reason = reason
        if self.state not in ("BRAKE", "POST_STOP"):
            self.begin_brake(now, reason)

    def begin_brake(self, now, reason):
        self.stop_reason = reason
        self.brake_initial_v, self.brake_initial_omega = self.last_v_cmd, self.last_cmd_omega
        self.stop_since, self.stop_pose = None, None
        self.transition("BRAKE", now, reason)

    # [MODIFIED V2.1] 所有事件都校验源时间与采样间隔；无效事件仅留痕。
    def pose_event(self, a, b, now, name, key=None, fraction=None):
        ga, gb = self.gate_geometry(a), self.gate_geometry(b)
        gap = b["stamp"]-a["stamp"]
        quality = (0 < gap <= self.max_event_interpolation_gap+1e-6
                   and a.get("source") == b.get("source"))
        if fraction is None:
            fraction = ga[key]/(ga[key]-gb[key])
            # 车体投影包含 sin/cos，用插值姿态上的二分根细化前后端事件。
            if key != "e_parallel":
                lo, hi = 0.0, 1.0
                for _ in range(28):
                    mid = .5*(lo+hi)
                    value = self.gate_geometry(interpolate_pose(a,b,mid))[key]
                    if (value>=0)==(ga[key]>=0): lo=mid
                    else: hi=mid
                fraction=.5*(lo+hi)
        sample = interpolate_pose(a,b,fraction)
        ev = self.event(name,sample["stamp"],pose=sample,geometry=self.gate_geometry(sample),
                        interpolation_gap=gap,interpolation_valid=quality,event_valid=quality,
                        detection_delay=now-sample["stamp"],
                        bracket_normal_speed=(ga["e_parallel"]-gb["e_parallel"])/gap)
        if not quality:
            self.invalid_event_count += 1
            self.source_time_issue = True
            self.abort(now,"invalid_event_interpolation: "+name)
        return ev

    # [MODIFIED M1/M2] 起跑线事件：插值计时、检测延迟单独保存、重新初始化。
    # [CMP-M2] 只用新鲜源时间对应的相邻样本确认起点和首次正向门线穿越。
    def process_pose(self, p, now):
        if self.last_pose_stamp is not None and p["stamp"] <= self.last_pose_stamp:
            return
        a = self.previous_pose
        self.last_pose_stamp = p["stamp"]
        if self.state=="RUN_UP" and a is not None:
            za,_ = self.start_coordinates(a)
            zb,_ = self.start_coordinates(p)
            if za<0<=zb:
                q = interpolate_pose(a,p,-za/(zb-za))
                _, lateral = self.start_coordinates(q)
                yawerr = abs(wrap(q["yaw"]-self.start_yaw))
                gap_ok = (p["stamp"]-a["stamp"]<=self.max_event_interpolation_gap+1e-6
                          and a.get("source")==p.get("source"))
                settled = self.speed_ready_since is not None and now-self.speed_ready_since>=self.start_speed_settle
                errors = {"lateral_m":lateral,"heading_error_deg":math.degrees(yawerr),
                          "speed_error_mps":q["speed"]-self.v_const}
                if not gap_ok or abs(lateral)>self.start_lateral_tolerance or yawerr>math.radians(self.start_heading_tolerance_deg) or abs(q["speed"]-self.v_const)>self.start_speed_tolerance or not settled:
                    self.event("start_rejected",q["stamp"],pose=q,speed_settled=settled,
                               interpolation_valid=gap_ok,errors=errors)
                    if not gap_ok:
                        self.invalid_event_count+=1
                        self.source_time_issue=True
                    self.abort(now,"start_conditions_not_met")
                else:
                    try:
                        plan = self.make_plan(q)
                    except ValueError as exc:
                        self.abort(now,"start_plan_rejected: "+str(exc))
                    else:
                        self.t0,self.plan=q["stamp"],plan
                        self.filtered_sigma_d=plan["sigma_0"]
                        self.filtered_sigma_dot=0.0
                        self.event("task_start",self.t0,pose=q,plan=plan,errors=errors,
                                   detection_delay=now-self.t0,interpolation_gap=p["stamp"]-a["stamp"],
                                   interpolation_valid=True,event_valid=True)
                        self.transition("GUIDANCE",now,"start_line_crossed")
        if self.t0 is not None and a is not None and self.state!="DONE":
            ga,gb=self.gate_geometry(a),self.gate_geometry(p)
            if ga["e_parallel"]>0>=gb["e_parallel"]:
                ev=self.pose_event(a,p,now,"center_crossing_forward",key="e_parallel")
                if self.first_crossing is None and ev["event_valid"]:
                    self.first_crossing=ev
                    if self.state in ("GUIDANCE","TERMINAL_PASS"):
                        self.transition("POST_CROSS",now,"first_center_crossing")
            elif ga["e_parallel"]<=0<gb["e_parallel"]:
                self.pose_event(a,p,now,"center_crossing_reverse",key="e_parallel")
            target=self.t0+self.desired_impact_time
            if self.terminal_snapshot is None and a["stamp"]<=target<=p["stamp"]:
                ev=self.pose_event(a,p,now,"prescribed_time_T",fraction=(target-a["stamp"])/(p["stamp"]-a["stamp"]))
                if ev["event_valid"]:
                    self.terminal_snapshot=ev
        self.previous_pose=dict(p)

    # [RETAINED + MODIFIED M8] 原半角/Recovery/滤波算法，新增每个阶段的真实记录。
    def guidance_command(self, p, vr, sr, kt, dt, row):
        R = row["relative_dist"]
        los = math.atan2(self.target_y-p["y"], self.target_x-p["x"])
        sigma, lam = wrap(p["yaw"]-los), wrap(los-self.lambda_desired)
        chi_raw, chi = sr-R, max(sr-R, 0.0)
        lamreg = lam if abs(lam) > self.lambda_half_min else math.copysign(self.lambda_half_min, lam)
        sigma_ha = 2*math.atan(kt*chi/(max(R, self.R_half_min)*lamreg))
        vmax = self.sigma_lambda_max*min(1.0, R/self.recovery_fade_distance)
        sl = clip(self.lambda_corr_gain*max(R, self.R_corr_min)*lam/max(vr, self.v_corr_min), -math.sin(vmax), math.sin(vmax))
        sigma_lam = math.asin(sl)
        muchi = clip((self.chi_recovery_th-chi)/self.chi_recovery_th, 0, 1)
        mulam = clip((abs(lam)-self.lambda_recovery_th)/self.lambda_recovery_band, 0, 1)
        wchi, wlam = muchi*muchi*(3-2*muchi), mulam*mulam*(3-2*mulam)
        wrec = wchi*wlam
        blend_delta = wrap(sigma_lam-sigma_ha)
        sigma_c = wrap(sigma_ha+wrec*blend_delta)
        sigma_f_previous = self.filtered_sigma_d
        nu_unlimited = wrap(sigma_c-self.filtered_sigma_d)/self.tau
        nraw = clip(nu_unlimited, -self.sigma_dot_limit, self.sigma_dot_limit)
        self.filtered_sigma_dot += self.sigma_dot_filter_alpha*(nraw-self.filtered_sigma_dot)
        self.filtered_sigma_d = wrap(self.filtered_sigma_d+self.filtered_sigma_dot*dt)
        los_rate = -vr*math.sin(sigma)/max(R, self.R_los_min)
        raw = los_rate+self.filtered_sigma_dot-self.a_gain*wrap(sigma-self.filtered_sigma_d)
        qr, qf, qt = wrec*abs(blend_delta), abs(wrap(self.filtered_sigma_d-sigma_c)), abs(wrap(sigma-self.filtered_sigma_d))
        row.update({"guidance_valid": 1, "chi_raw": chi_raw, "chi_used": chi,
                    "sigma_actual_rad": sigma, "lambda_actual_rad": los, "lambda_error_rad": lam,
                    "sigma_HA_rad": sigma_ha, "sigma_lambda_rad": sigma_lam,
                    "sigma_c_rad": sigma_c, "sigma_f_rad": self.filtered_sigma_d,
                    "sigma_lambda_limit_rad": vmax, "nu_raw_rad_s": nraw,
                    "sigma_f_previous_rad": sigma_f_previous, "nu_unlimited_rad_s": nu_unlimited,
                    "nu_sigma_rad_s": self.filtered_sigma_dot, "los_rate_raw": los_rate,
                    "w_chi": wchi, "w_lambda": wlam, "w_rec": wrec,
                    "psi_HA_rad": wrap(lam+sigma_ha), "lambda_regularized_rad": lamreg,
                    "q_recovery_rad": qr, "q_filter_rad": qf, "q_tracking_rad": qt,
                    "q_sigma_rad": qr+qf+qt,
                    "a_recovery_rad": wrec*blend_delta,
                    "a_filter_rad": wrap(self.filtered_sigma_d-sigma_c),
                    "z_tracking_rad": wrap(sigma-self.filtered_sigma_d),
                    "recovery_branch_wrapped": int(abs((sigma_lam-sigma_ha)-blend_delta)>math.pi)})
        active = wrec >= self.recovery_event_threshold
        if active != self.recovery_active:
            if active:
                self.recovery_activation_count += 1
            self.event("recovery_enter" if active else "recovery_exit",row["stamp"],
                       w_rec=wrec,threshold=self.recovery_event_threshold,chi_raw=chi_raw,
                       lambda_error_rad=lam,psi_rad=row.get("psi_rad",NAN))
            self.recovery_active=active
        return raw

    def tick(self, now, p, feedback_ok=True, feedback_reason="", command_connected=True):
        if self.boot_time is None:
            self.boot_time, self.state_time = now, now
        dt = 1/self.control_hz if self.last_now is None else now-self.last_now
        self.last_now = now
        if not finite(dt) or dt <= 0 or dt > self.max_control_gap:
            self.abort(now, "control_clock_or_gap")
            dt = 1/self.control_hz
        row = {"stamp": now, "dt": dt, "time": now-self.t0 if self.t0 is not None else NAN,
               "t0": self.t0 if self.t0 is not None else NAN, "feedback_valid": int(feedback_ok),
               "feedback_reason": feedback_reason, "guidance_valid": 0, "schedule_valid": 0,
               "v_r": NAN, "S_r": NAN, "K_t": NAN, "tgo": NAN}
        g = self.gate_geometry(p) if p is not None else None
        if p is not None:
            row.update(g)
            row.update({"pos_x": p["x"], "pos_y": p["y"], "yaw_actual_rad": p["yaw"],
                        "speed_actual": p["speed"], "pose_stamp": p["stamp"],
                        "relative_dist": math.hypot(self.target_x-p["x"], self.target_y-p["y"])})
            zstart, ystart = self.start_coordinates(p)
            row.update({"start_progress": zstart, "start_lateral": ystart})
        if self.state == "WAIT_READY":
            if now-self.boot_time > self.wait_feedback_timeout:
                self.abort(now, "initial_feedback_timeout")
            elif feedback_ok and p is not None and command_connected:
                # [MODIFIED V2.3] 运动条件不变；先保存并显示不通过的具体项。
                self.initial_readiness_result = self.initial_readiness(p)
                self.event("initial_readiness_check", now, **self.initial_readiness_result)
                if not self.initial_readiness_result["ready"]:
                    self.abort(now, "initial_placement_or_speed_invalid")
                else:
                    try:
                        self.make_plan({"x": self.start_x, "y": self.start_y, "yaw": self.start_yaw})
                    except ValueError as exc:
                        self.abort(now, "preflight_plan_rejected: " + str(exc))
                    else:
                        self.runup_time = now
                        self.previous_pose = dict(p)
                        self.last_pose_stamp = p["stamp"]
                        self.transition("RUN_UP", now, "feedback_and_placement_ready")
        elif self.state not in ("BRAKE", "POST_STOP", "DONE") and not feedback_ok:
            self.abort(now, "feedback_invalid: " + feedback_reason)
        if self.state in ("RUN_UP","GUIDANCE","TERMINAL_PASS","POST_CROSS") and not command_connected:
            self.abort(now,"command_subscriber_lost")
        if self.state == "RUN_UP":
            if abs(p["speed"]-self.cruise_speed) <= self.start_speed_tolerance:
                if self.speed_ready_since is None:
                    self.speed_ready_since = now
            else:
                self.speed_ready_since = None
            if now-self.runup_time > self.runup_timeout:
                self.abort(now, "runup_timeout")
        if p is not None and feedback_ok:
            self.process_pose(p, now)
        t = now-self.t0 if self.t0 is not None else NAN
        if self.t0 is not None:
            vr, sr, kt = self.schedule(t)
            row.update({"time": t, "t0": self.t0, "tgo": self.desired_impact_time-t,
                        "v_r": vr, "S_r": sr, "K_t": kt,
                        "schedule_valid": int(0 <= t <= self.desired_impact_time),
                        "pose_time": p["stamp"]-self.t0 if p else NAN})
            if p is not None:
                row.update({"chi_raw": sr-row["relative_dist"], "chi_used": max(sr-row["relative_dist"], 0), "zeta": sr-g["e_parallel"]})
                # 与 pose 同时刻的参考速度，避免把控制时刻误差当作速度失配。
                tp=p["stamp"]-self.t0
                if 0<=tp<=self.desired_impact_time:
                    vr_pose=self.schedule(tp)[0]
                    row.update({"v_r_at_pose":vr_pose,"speed_mismatch_at_pose":p["speed"]-vr_pose})
            if self.state in ("GUIDANCE", "TERMINAL_PASS") and t > self.desired_impact_time+self.task_overtime:
                self.abort(now, "passage_timeout")
        # [CMP-M3] 仅数值保护；不重置滤波器，触发后不回切。
        if self.state=="GUIDANCE":
            reason = ""
            if row["relative_dist"]<=self.terminal_guard_R:
                reason="near_gate_singularity_guard"
            elif t>=self.desired_impact_time:
                reason="scheduled_distance_exhausted"
            if reason:
                self.terminal_reason=reason
                self.terminal_activation_stamp=now
                self.event("terminal_protection",now,reason=reason,geometry=g,
                           R=row["relative_dist"],tgo=row["tgo"])
                self.transition("TERMINAL_PASS",now,reason)
        if self.recovery_active and self.state!="GUIDANCE":
            self.event("recovery_exit",now,reason="guidance_inactive",threshold=self.recovery_event_threshold)
            self.recovery_active=False
        # [CMP-M4] 停车与计分分开：指标截止中心过线，继续驶出后再制动。
        if self.state=="POST_CROSS":
            elapsed=now-self.first_crossing["stamp"]
            if -g["e_parallel"]>=self.post_cross_distance:
                self.begin_brake(now,"post_cross_distance_reached")
            elif elapsed>self.post_cross_timeout:
                self.abort(now,"post_cross_timeout")
        v, raw = 0.0, 0.0
        if self.state == "RUN_UP":
            v = self.v_const*clip((now-self.runup_time)/self.runup_ramp_duration,0.0,1.0)
            raw = self.runup_heading_gain*wrap(self.start_yaw-p["yaw"])
            row["heading_target_rad"] = self.start_yaw
        elif self.state == "GUIDANCE":
            v = vr
            raw = self.guidance_command(p, vr, sr, kt, dt, row)
        elif self.state in ("TERMINAL_PASS", "POST_CROSS"):
            v = self.v_const
            raw = self.terminal_heading_gain*wrap(self.lambda_desired-p["yaw"])
            row["heading_target_rad"] = self.lambda_desired
        elif self.state == "BRAKE":
            v = max(0.0, self.last_v_cmd-self.a_b*dt)
            raw = self.brake_initial_omega*v/max(self.brake_initial_v, 1e-6)
            if v <= 1e-9 and feedback_ok and p is not None and abs(p["speed"]) <= self.stop_speed_tolerance:
                if self.stop_since is None:
                    self.stop_since, self.stop_pose = now, dict(p)
                elif math.hypot(p["x"]-self.stop_pose["x"], p["y"]-self.stop_pose["y"]) > self.stop_position_tolerance or abs(wrap(p["yaw"]-self.stop_pose["yaw"])) > math.radians(self.stop_heading_tolerance_deg):
                    self.stop_since, self.stop_pose = now, dict(p)
                if now-self.stop_since >= self.stop_confirm_hold:
                    self.stop_confirmed = True
                    self.event("stop_confirmed", now)
                    self.transition("POST_STOP", now, "feedback_stopped")
            else:
                self.stop_since = None
            if self.state == "BRAKE" and now-self.state_time >= self.brake_timeout:
                self.aborted = True
                self.event("stop_not_confirmed", now)
                self.transition("POST_STOP", now, "brake_timeout_unconfirmed")
                v, raw = 0.0, 0.0
        elif self.state == "POST_STOP":
            if now-self.state_time >= self.post_stop_record:
                self.transition("DONE", now, "recording_finished")
        # [MODIFIED M6/M7] 明确保存 raw -> filter -> slew -> saturation 全链。
                # [MODIFIED] 末段加快响应，保留滤波状态的连续性
        alpha = (self.terminal_omega_filter_alpha
                 if self.state in ("TERMINAL_PASS", "POST_CROSS")
                 else self.omega_filter_alpha)
        self.filtered_omega += alpha * (raw - self.filtered_omega)
        # [CMP-M5] 方法内 EMA 之后注入扰动，再走共同 slew/saturation。
        disturbance = self.dist_omega_val if (self.inject_disturbance and
            self.state in ("GUIDANCE","TERMINAL_PASS","POST_CROSS") and
            self.dist_start_time <= t < self.dist_start_time+self.dist_duration) else 0.0
        requested = self.filtered_omega+disturbance
        slew = self.last_cmd_omega+clip(requested-self.last_cmd_omega, -self.max_yaw_accel*dt, self.max_yaw_accel*dt)
        cmd = clip(slew, -self.max_angular, self.max_angular)
        zero_override = self.force_zero or self.state in ("WAIT_READY", "POST_STOP", "DONE") or (self.state == "BRAKE" and v <= 1e-9)
        if zero_override:
            v, cmd = 0.0, 0.0
        self.last_v_cmd, self.last_cmd_omega = v, cmd
        row.update({"state": self.state, "terminal_reason": self.terminal_reason,
                    "stop_reason": self.stop_reason, "aborted": int(self.aborted),
                    "v_cmd": v, "omega_raw": raw, "omega_filtered": self.filtered_omega,
                    "omega_slew": slew, "omega_cmd": cmd,
                    "omega_nominal": self.filtered_omega, "dist_omega": disturbance,
                    "omega_requested": requested, "omega_filter_residual": self.filtered_omega-raw,
                    "omega_slew_residual": slew-requested,
                    "omega_saturation_residual": clip(slew, -self.max_angular, self.max_angular)-slew,
                    "omega_stop_override_residual": cmd-clip(slew, -self.max_angular, self.max_angular),
                    "stop_override": int(zero_override), "stop_confirmed": int(self.stop_confirmed),
                    "force_zero":int(self.force_zero),"invalid_event_count":self.invalid_event_count})
        if self.t0 is not None:
            row["e_v"] = row.get("speed_actual",NAN)-self.v_const
            row["protection_active"] = int(self.state=="TERMINAL_PASS")
        row["method"] = self.method
        row["case_id"] = self.case_id
        return row

    def summary(self):
        crossing=self.first_crossing
        completed=bool(self.state=="DONE" and not self.aborted and self.stop_confirmed
                       and crossing and self.invalid_event_count==0)
        metrics=None
        if crossing:
            g,p=crossing["geometry"],crossing["pose"]
            metrics={"t_f_s":crossing["time"],"e_T_s":crossing["time"]-self.desired_impact_time,
                     "e_p_m":g["e_p"],"e_theta_deg":g["psi_deg"],"e_v_mps":p["speed"]-self.v_const}
        return {"version":VERSION,"case_id":self.case_id,"method":self.method,
                "state":self.state,"aborted":self.aborted,"stop_reason":self.stop_reason,
                "stop_confirmed":self.stop_confirmed,"initial_readiness":self.initial_readiness_result,
                "t0":self.t0,"plan":self.plan,"terminal_reason":self.terminal_reason,
                "first_center_crossing":crossing,"at_T":self.terminal_snapshot,
                "crossing_metrics":metrics,"trial_completed_with_valid_events":completed,
                "crossing_time_error":metrics["e_T_s"] if metrics else NAN,
                "invalid_event_count":self.invalid_event_count,"event_quality_valid":self.invalid_event_count==0,
                "terminal_activation_stamp":self.terminal_activation_stamp,
                "protection_active_before_center_crossing":bool(crossing and self.terminal_activation_stamp is not None and self.terminal_activation_stamp<=crossing["stamp"]),
                "protection_duration_before_crossing_s":max(0.0,crossing["stamp"]-self.terminal_activation_stamp) if crossing and self.terminal_activation_stamp is not None else 0.0,
                "recovery_activation_count":self.recovery_activation_count,
                "recovery_event_threshold":self.recovery_event_threshold,
                "clearance_enabled":self.clearance_enabled,
                "center_crossing_clearance_margin":crossing["geometry"]["clearance_margin"] if crossing else NAN,
                "clearance_condition_at_crossing":bool(crossing["geometry"]["clearance_margin"]>0) if crossing and self.clearance_enabled else None,
                "note":"完成标志指有效过线和停车记录；不代表零时间误差。未启用实测尺寸时不报告净空。"}


    # [RETAINED] 以下数学例程来自用户原代码；无路径候选时改为拒绝执行。

    def sat(self, x, min_val, max_val):
        return max(min_val, min(max_val, x))

    def normalize_angle(self, angle):
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def calc_S_max(self, v0, vg, td):
        t_acc = (self.v_max - v0) / self.a_f
        t_dec = (self.v_max - vg) / self.a_b
        if t_acc + t_dec <= td:
            t_cr = td - t_acc - t_dec
            return (v0 + self.v_max) / 2 * t_acc + self.v_max * t_cr + (self.v_max + vg) / 2 * t_dec
        t1 = (vg - v0 + self.a_b * td) / (self.a_f + self.a_b)
        vp = v0 + self.a_f * t1
        return (v0 + vp) / 2 * t1 + (vp + vg) / 2 * (td - t1)

    def calc_S_min(self, v0, vg, td):
        t_dec = (v0 - self.v_min) / self.a_b
        t_acc = (vg - self.v_min) / self.a_f
        if t_dec + t_acc <= td:
            t_cr = td - t_dec - t_acc
            return (v0 + self.v_min) / 2 * t_dec + self.v_min * t_cr + (self.v_min + vg) / 2 * t_acc
        t1 = (v0 - vg + self.a_f * td) / (self.a_b + self.a_f)
        vv = v0 - self.a_b * t1
        return (v0 + vv) / 2 * t1 + (vv + vg) / 2 * (td - t1)

    def mod2pi(self, x):
        return x - 2.0 * math.pi * math.floor(x / (2.0 * math.pi))

    def dubins_length(self, x0, y0, yaw0, x1, y1, yaw1, rho):
        if rho <= 1e-06:
            return math.hypot(x1 - x0, y1 - y0)
        dx, dy = (x1 - x0, y1 - y0)
        d = math.hypot(dx, dy) / rho
        if d < 1e-09:
            return abs(self.normalize_angle(yaw1 - yaw0)) * rho
        theta = self.mod2pi(math.atan2(dy, dx))
        alpha = self.mod2pi(yaw0 - theta)
        beta = self.mod2pi(yaw1 - theta)
        sa, sb = (math.sin(alpha), math.sin(beta))
        ca, cb = (math.cos(alpha), math.cos(beta))
        cab = math.cos(alpha - beta)
        cand = []
        p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
        if p2 >= 0:
            tmp = math.atan2(cb - ca, d + sa - sb)
            cand.append(self.mod2pi(-alpha + tmp) + math.sqrt(p2) + self.mod2pi(beta - tmp))
        p2 = 2 + d * d - 2 * cab + 2 * d * (-sa + sb)
        if p2 >= 0:
            tmp = math.atan2(ca - cb, d - sa + sb)
            cand.append(self.mod2pi(alpha - tmp) + math.sqrt(p2) + self.mod2pi(-beta + tmp))
        p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
        if p2 >= 0:
            p = math.sqrt(p2)
            tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
            cand.append(self.mod2pi(-alpha + tmp) + p + self.mod2pi(-beta + tmp))
        p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
        if p2 >= 0:
            p = math.sqrt(p2)
            tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
            cand.append(self.mod2pi(alpha - tmp) + p + self.mod2pi(beta - tmp))
        tmp = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8.0
        if abs(tmp) <= 1:
            p = self.mod2pi(2.0 * math.pi - math.acos(tmp))
            t = self.mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + 0.5 * p)
            cand.append(t + p + self.mod2pi(alpha - beta - t + p))
        tmp = (6 - d * d + 2 * cab + 2 * d * (-sa + sb)) / 8.0
        if abs(tmp) <= 1:
            p = self.mod2pi(2.0 * math.pi - math.acos(tmp))
            t = self.mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + 0.5 * p)
            cand.append(t + p + self.mod2pi(beta - alpha - t + p))
        if not cand:
            raise ValueError("Dubins screening produced no valid candidate")
        return min(cand) * rho


# [ADDED M6-M9] 列名显式标注单位。未运行的链条字段保持 NaN。
TELEMETRY_FIELDS = """stamp time t0 pose_stamp pose_time odom_stamp
pose_rx_age odom_rx_age pose_source_age odom_source_age pose_odom_skew
dt state terminal_reason stop_reason aborted feedback_valid feedback_reason
pos_x pos_y yaw_actual_rad yaw_actual_deg speed_actual odom_vy_center omega_odom
omega_pose_fd relative_dist start_progress start_lateral
e_parallel e_perp psi_rad psi_deg body_normal_half_extent body_lateral_half_extent
front_to_gate rear_to_gate clearance_margin
tgo v_r v_r_at_pose speed_mismatch_at_pose v_cmd S_r chi_raw chi_used zeta K_t schedule_valid guidance_valid
lambda_actual_rad lambda_error_rad sigma_actual_rad
sigma_HA_rad sigma_lambda_rad sigma_lambda_limit_rad sigma_c_rad sigma_f_rad
lambda_regularized_rad sigma_f_previous_rad nu_unlimited_rad_s nu_raw_rad_s nu_sigma_rad_s los_rate_raw
w_chi w_lambda w_rec psi_HA_rad q_recovery_rad q_filter_rad q_tracking_rad q_sigma_rad
a_recovery_rad a_filter_rad z_tracking_rad recovery_branch_wrapped
heading_target_rad omega_raw omega_filtered omega_slew omega_cmd
omega_filter_residual omega_slew_residual omega_saturation_residual
omega_stop_override_residual omega_odom_minus_cmd stop_override stop_confirmed
force_zero invalid_event_count command_sequence command_publish_stamp
feedback_cmd_stamp feedback_cmd_v feedback_cmd_omega feedback_cmd_state
omega_odom_minus_matched_cmd speed_odom_minus_matched_cmd
pose_fd_start_stamp pose_fd_mid_stamp normal_speed_pose_fd lateral_speed_pose_fd""".split()
TELEMETRY_FIELDS += "pose_velocity_stamp pose_velocity_alignment pose_velocity_before_stamp pose_velocity_after_stamp".split()
# [ADDED V2.2] 采用的时间基准与原始驱动时间同时保留。
TELEMETRY_FIELDS += "odom_stamp_source odom_header_stamp odom_header_age odom_header_minus_receipt odom_header_delay".split()

POSE_FIELDS = """stamp time header_stamp receipt_stamp receipt_wall seq frame_id
stamp_source valid marker_x marker_y marker_z qx qy qz qw marker_yaw_rad
center_x center_y yaw_rad yaw_unwrapped_rad vx_fd vy_fd omega_pose_fd
fd_start_stamp fd_mid_stamp""".split()
ODOM_FIELDS = """stamp time header_stamp receipt_stamp receipt_wall seq frame_id child_frame_id
stamp_source valid vx_raw vy_raw omega_z_raw vx_center vy_center
variance_vx variance_vy variance_omega_z""".split()
ODOM_FIELDS += "header_minus_receipt header_delay rejection_reason".split()

# [ADDED V2.1] 独立命令流：stamp 是发布调用前的 ROS 时刻。
COMMAND_FIELDS = """stamp time sequence control_stamp state reason v_cmd omega_cmd
omega_raw omega_filtered omega_slew stop_override force_zero""".split()


TELEMETRY_FIELDS += "method case_id e_p e_v protection_active omega_nominal dist_omega omega_requested".split()
COMMAND_FIELDS += "omega_nominal dist_omega omega_requested".split()



# [CMP-M7] 采样/指令积分的窗口明确限定为首次有效中心过线之前。
def analyze_recorded_run(directory, summary, config):
    cross=summary.get("first_center_crossing")
    t0=summary.get("t0")
    if not cross or t0 is None:
        return {"available":False,"reason":"no valid observed center crossing"}
    end=cross["stamp"]
    def read(stem):
        with open(os.path.join(directory,stem+".csv"),newline="",encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    def number(row,key):
        try:
            return float(row.get(key,"nan"))
        except (TypeError,ValueError):
            return NAN
    commands=read("commands")
    effort=duration=0.0
    peak=0.0
    for i,row in enumerate(commands):
        a=number(row,"stamp")
        b=number(commands[i+1],"stamp") if i+1<len(commands) else end
        overlap=max(0.0,min(b,end)-max(a,t0))
        w=number(row,"omega_cmd")
        if overlap>0 and finite(w):
            effort+=w*w*overlap
            duration+=overlap
            peak=max(peak,abs(w))
    poses=[r for r in read("pose_raw") if number(r,"valid")==1]
    length=pose_coverage=0.0
    max_gap=0.0
    for a,b in zip(poses,poses[1:]):
        ta,tb=number(a,"stamp"),number(b,"stamp")
        lo,hi=max(ta,t0),min(tb,end)
        if hi<=lo or tb<=ta:
            continue
        dx=number(b,"center_x")-number(a,"center_x")
        dy=number(b,"center_y")-number(a,"center_y")
        length+=math.hypot(dx,dy)*(hi-lo)/(tb-ta)
        pose_coverage+=hi-lo
        max_gap=max(max_gap,tb-ta)
    telemetry=read("telemetry")
    budget={k:0.0 for k in ("B_recovery_m","B_filter_m","B_tracking_m","guidance_coverage_s","recovery_active_s")}
    # Left-hold diagnostic integration of pointwise look-angle discrepancies.
    # Excludes protection, POST_CROSS and data beyond min(tf,T).
    for a,b in zip(telemetry,telemetry[1:]):
        ta,tb=number(a,"stamp"),number(b,"stamp")
        overlap=max(0.0,min(tb,end,t0+config["desired_impact_time"])-max(ta,t0))
        if overlap<=0 or number(a,"guidance_valid")!=1:
            continue
        budget["guidance_coverage_s"]+=overlap
        for column,key in (("q_recovery_rad","B_recovery_m"),("q_filter_rad","B_filter_m"),("q_tracking_rad","B_tracking_m")):
            q=number(a,column)
            if finite(q):
                budget[key]+=config["v_const"]*q*overlap
        if number(a,"w_rec")>=config["recovery_event_threshold"]:
            budget["recovery_active_s"]+=overlap
    return {"available":True,"window":"actual source/publication timestamps [t0,first center crossing]",
            "omega_cmd_peak_radps":peak,"J_omega_cmd_rad2_per_s":effort,
            "L_mocap_polyline_m":length,"command_coverage_s":duration,
            "pose_coverage_s":pose_coverage,"max_pose_gap_s":max_gap,
            "guidance_only_discrepancy_budgets":budget,
            "budget_note":"along actual motion; excludes protection; sampled estimates, not counterfactual effects or certified uncertainty bounds"}


class RunLogger:
    """原始回调数据和控制周期数据分开；只写本次运行自己的目录。"""

    def __init__(self, config):
        root = os.path.abspath(os.path.expanduser(config["log_dir"]))
        name = datetime.now().strftime("proposed_cmp_v1_%Y%m%d_%H%M%S_%f") + "_" + str(os.getpid())
        self.directory = os.path.join(root, name)
        os.makedirs(self.directory, exist_ok=False)
        self.lock = threading.RLock()
        self.closed = False
        self.handles, self.writers = {}, {}
        self.last_flush = time.monotonic()
        self.flush_interval = config["flush_interval"]
        for stem, fields in (("telemetry", TELEMETRY_FIELDS), ("pose_raw", POSE_FIELDS),
                             ("odom_raw", ODOM_FIELDS), ("commands", COMMAND_FIELDS)):
            handle = open(os.path.join(self.directory, stem + ".csv"), "w", newline="", encoding="utf-8")
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            self.handles[stem], self.writers[stem] = handle, writer
        self.events_file = open(os.path.join(self.directory, "events.jsonl"), "w", encoding="utf-8")
        try:
            with open(__file__, "rb") as source:
                source_bytes=source.read()
            sha=hashlib.sha256(source_bytes).hexdigest()
            with open(os.path.join(self.directory,"controller_used.py"),"wb") as output:
                output.write(source_bytes)
        except OSError:
            sha = "unavailable"
        self.metadata = {
            "version": VERSION, "script_sha256": sha, "config": dict(config),
            "created_local": datetime.now().isoformat(), "t0": None,
            "units": {"position": "m", "speed": "m/s", "time": "s",
                      "angle": "rad unless name ends in _deg", "omega": "rad/s"},
            "coordinate_convention": "e_parallel=hg dot(pg-p); e_perp=hg_perp dot(pg-p); experimental e_p=-e_perp; psi=wrap(theta-theta_g)",
            "center_transform": "p_center=p_marker+Rot(theta_vehicle)*mocap_center_offset",
            "odom_convention": "twist axes assumed body aligned; v_center=(vx-wz*offset_y,vy+wz*offset_x)",
            "omega_odom_status": "driver-provided feedback; independent physical measurement not verified",
            "pose_fd_status": "unfiltered numerical derivative for diagnosis only; not a certified disturbance bound",
            "fd_timestamp": "finite-difference velocities and yaw rates represent [fd_start_stamp,stamp], centered at fd_mid_stamp",
            "budget_scope": "guidance_valid=1 only; terminal heading control has its own omega_raw; inactive look-angle fields are NaN",
            "schedule_scope": "S0=v_const*T; v_ref=v_const; Sr=v_const*(T-time) on [0,T]. After T separate heading protection; schedule_valid=0",
            "disturbance_pipeline": "omega_raw -> method EMA -> omega_nominal + dist_omega -> omega_requested -> slew -> saturation -> omega_cmd",
            "source_guidance": ["itacg_disturbance(1).py", "itacg_uncertainty_startline_y15_v2(1).py"],
            "io_framework": "experiment1-v2.3, receipt/header clock compatibility retained",
            "prestart_time": "after finalization, time=stamp-t0 including negative prestart rows",
            "command_timestamp": "commands.csv stamp is sampled just before publish; records issued commands, not driver application times",
            # [ADDED V2.2] 不把接收时间对齐宣称为传感器采集时刻对齐。
            "odom_timestamp": "odom_stamp_mode=receipt uses local ROS reception time; header uses driver stamp with receipt fallback if unavailable. Mode is fixed for this run; raw header and reception timestamps are retained",
            "odom_freshness": "monotonic reception watchdog retained. Nonzero valid headers must progress; receipt mode also rejects added header-to-reception delay above feedback_timeout relative to the best observed offset. Absolute acquisition latency is unknown",
            "odom_header_delay": "extra delay relative to the best accepted header/monotonic-reception offset, not absolute communication latency; NaN if header unavailable",
            "source_age_columns": "pose_source_age and odom_source_age use the effective selected stamp; odom_header_age separately retains raw driver age",
            "velocity_alignment": "pose stamp is matched to odom effective stamps; receipt mode approximates measurement timing and does not remove unknown communication delay",
            "feedback_command_alignment": "matched columns use the last issued command strictly before odom_stamp (left limit for equal timestamps); unmatched or unavailable values are NaN",
            "legacy_unaligned_column": "omega_odom_minus_cmd compares feedback with this cycle's new command; diagnostic only; do not integrate it as an actuator error budget",
            "filter_convention": "fixed EMA coefficients retained; effective tau=dt*(1-alpha)/alpha; not a fixed-time-constant implementation under variable dt",
            "nominal_design_flags": "plan reports gain conditions and matching error only; they are not certification of ideal tracking or nominal convergence",
            "nominal_reference": "not generated online; build an independent reference offline from the recorded task, plan, entry errors and valid nominal assumptions",
            "event_state": "events.state is the controller state at detection; align commands.csv to the event source stamp for issued-control mode",
            "geometry_status": "disabled by default; explicit measured dimensions required when enabled; center-crossing snapshot only",
            "startup_check": "initial_readiness_check event and summary.initial_readiness retain measured pose/speed, thresholds and every failed item; common comparison thresholds",
            "telemetry_fields": TELEMETRY_FIELDS,
        }
        self.config=dict(config)
        self.write_json("metadata.json", self.metadata)

    def write_json(self, filename, data):
        path = os.path.join(self.directory, filename)
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(json_safe(data), handle, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(path + ".tmp", path)

    def write(self, stem, row):
        with self.lock:
            if self.closed:
                return
            writer = self.writers[stem]
            unknown = set(row)-set(writer.fieldnames)
            if unknown:
                raise ValueError("Unknown log fields: " + str(sorted(unknown)))
            writer.writerow({key: row.get(key, NAN) for key in writer.fieldnames})
            self.flush_if_due()

    def event(self, event):
        with self.lock:
            if not self.closed:
                self.events_file.write(json.dumps(json_safe(event), ensure_ascii=False, allow_nan=False) + "\n")
                self.flush_if_due()

    def flush_if_due(self):
        if time.monotonic()-self.last_flush >= self.flush_interval:
            for handle in list(self.handles.values()) + [self.events_file]:
                handle.flush()
            self.last_flush = time.monotonic()

    def finish(self, summary):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for handle in list(self.handles.values()) + [self.events_file]:
                handle.flush()
                handle.close()
            t0 = summary.get("t0")
            if t0 is not None:
                # 保留所有原始时间戳，只补齐起跑前的相对时间。
                for stem in self.writers:
                    path = os.path.join(self.directory, stem + ".csv")
                    with open(path, newline="", encoding="utf-8") as src, open(path + ".tmp", "w", newline="", encoding="utf-8") as dst:
                        reader = csv.DictReader(src)
                        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
                        writer.writeheader()
                        for row in reader:
                            row["time"] = float(row["stamp"])-t0
                            if stem == "telemetry":
                                row["t0"] = t0
                                row["pose_time"] = float(row["pose_stamp"])-t0
                            writer.writerow(row)
                    os.replace(path + ".tmp", path)
                path = os.path.join(self.directory, "events.jsonl")
                with open(path, encoding="utf-8") as src, open(path + ".tmp", "w", encoding="utf-8") as dst:
                    for line in src:
                        ev = json.loads(line)
                        ev["time"] = ev["stamp"]-t0
                        dst.write(json.dumps(ev, ensure_ascii=False, allow_nan=False) + "\n")
                os.replace(path + ".tmp", path)
            self.metadata["t0"] = t0
            self.write_json("metadata.json", self.metadata)
            # [CMP-M7] 使用已落盘的原始源时间/实际发布命令计算 [t0,tf]。
            try:
                summary["analysis_until_first_crossing"]=analyze_recorded_run(self.directory,summary,self.config)
            except Exception as exc:
                summary["postprocess_error"]=repr(exc)
            self.write_json("summary.json", summary)
            with zipfile.ZipFile(self.directory + ".zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for filename in ("metadata.json", "summary.json", "events.jsonl", "telemetry.csv",
                                 "pose_raw.csv", "odom_raw.csv", "commands.csv", "controller_used.py"):
                    path=os.path.join(self.directory,filename)
                    if os.path.isfile(path):archive.write(path,arcname=filename)


class ImpactTimeControlGuidance:
    """[MODIFIED] ROS 适配层；回调保存原始测量，控制循环使用加锁快照。"""

    def __init__(self, rospy, PoseStamped, Odometry, Twist, Float64, String):
        self.rospy, self.Twist = rospy, Twist
        rospy.init_node("proposed_gate_comparison", anonymous=True)
        config = {key: rospy.get_param("~" + key, value) for key, value in DEFAULTS.items()}
        self.core = GuidanceCore(config)
        self.logger = RunLogger(config)
        self.config = config
        self.lock = threading.RLock()
        self.control_lock = threading.RLock()
        self.pose, self.odom = None, None
        self.pose_fd = NAN
        self.yaw_unwrapped = None
        self.odom_history=deque(maxlen=256)
        # [ADDED V2.2] 头时间仅作连续性/额外延迟诊断，不要求驱动与主机同钟。
        self.odom_last_header = None
        self.odom_header_anchor = None  # (header_stamp, monotonic reception)
        self.command_history=deque(maxlen=4096)
        self.command_sequence=0
        self.io_error = ""
        self.closed = False
        self.event_cursor = 0
        self.cmd_pub = rospy.Publisher(config["cmd_topic"], Twist, queue_size=1)
        self.state_pub = rospy.Publisher(config["telemetry_prefix"] + "/state", String, queue_size=10)
        names = ("angular_vel", "sigma_actual", "sigma_desired", "lambda_actual", "lambda_error",
                 "relative_dist", "tgo", "speed_desired", "speed_actual", "sigma_lambda",
                 "sigma_dot", "los_rate_raw", "omega_raw", "omega_cmd", "yaw_actual",
                 "e_parallel", "e_perp", "psi", "w_rec", "omega_odom")
        self.pubs = {name: rospy.Publisher(config["telemetry_prefix"] + "/" + name, Float64, queue_size=10) for name in names}
        self.pose_sub = rospy.Subscriber(config["pose_topic"], PoseStamped, self.pose_callback, queue_size=100)
        self.odom_sub = rospy.Subscriber(config["odom_topic"], Odometry, self.odom_callback, queue_size=100)
        rospy.on_shutdown(self.shutdown_hook)
        rospy.loginfo("%s | 日志: %s | 等待新鲜定位/里程计及 cmd_vel 订阅者", VERSION, self.logger.directory)
        rospy.loginfo("起点=(%.3f, %.3f), yaw=%.1f deg, T=%.2f s, v0=%.2f, vg=%.2f; 过起始线计时", config["start_x"], config["start_y"], config["start_yaw_deg"], config["desired_impact_time"], config["v_const"], config["v_const"])
        rospy.loginfo("里程计时间模式=%s；原始头时间仍记录；动捕过线计时不变", config["odom_stamp_mode"])

    # [MODIFIED V2.2] 里程计独立选择时钟；不通过关闭全部头时间修复它。
    def source_stamp(self, msg, received, sensor="pose"):
        try:
            header = float(msg.header.stamp.to_sec())
        except (AttributeError, TypeError, ValueError, OverflowError):
            header = NAN
        if sensor == "odom" and self.config["odom_stamp_mode"] == "receipt":
            return received, header, "receipt"
        use_header = sensor == "odom" or self.config["use_header_stamps"]
        if use_header and finite(header) and header > 0:
            return header, header, "header"
        return received, header, "receipt_fallback"

    def pose_callback(self, msg):
        now, wall = self.rospy.Time.now().to_sec(), time.monotonic()
        stamp, header, source = self.source_stamp(msg, now)
        q, pos = msg.pose.orientation, msg.pose.position
        row = {"stamp": stamp, "header_stamp": header, "receipt_stamp": now, "receipt_wall": wall,
               "seq": msg.header.seq, "frame_id": msg.header.frame_id, "stamp_source": source,
               "marker_x": pos.x, "marker_y": pos.y, "marker_z": pos.z,
               "qx": q.x, "qy": q.y, "qz": q.z, "qw": q.w, "valid": 0}
        with self.lock:
            if self.closed:
                return
            norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
            if finite(pos.x, pos.y, q.x, q.y, q.z, q.w, stamp, norm) and norm > 1e-8:
                qx, qy, qz, qw = q.x/norm, q.y/norm, q.z/norm, q.w/norm
                yaw_marker = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
                yaw = wrap(yaw_marker+math.radians(self.config["mocap_yaw_offset_deg"]))
                dx, dy = self.config["mocap_center_offset_x"], self.config["mocap_center_offset_y"]
                x = pos.x+math.cos(yaw)*dx-math.sin(yaw)*dy
                y = pos.y+math.sin(yaw)*dx+math.cos(yaw)*dy
                if self.pose is None or stamp > self.pose["stamp"]:
                    vx, vy, omega = NAN, NAN, NAN
                    if self.pose is not None:
                        dt = stamp-self.pose["stamp"]
                        vx, vy = (x-self.pose["x"])/dt, (y-self.pose["y"])/dt
                        dyaw = wrap(yaw-self.pose["yaw"])
                        omega = dyaw/dt
                        self.yaw_unwrapped += dyaw
                    else:
                        self.yaw_unwrapped = yaw
                    self.pose_fd = omega
                    self.pose = {"x": x, "y": y, "yaw": yaw, "stamp": stamp,
                                 "receipt": now, "wall": wall, "source": source,
                                 "vx_fd":vx,"vy_fd":vy,
                                 "fd_start_stamp":stamp-dt if finite(vx) else NAN,
                                 "fd_mid_stamp":stamp-.5*dt if finite(vx) else NAN}
                    row.update({"valid": 1, "marker_yaw_rad": yaw_marker, "center_x": x,
                                "center_y": y, "yaw_rad": yaw, "yaw_unwrapped_rad": self.yaw_unwrapped,
                                "vx_fd": vx, "vy_fd": vy, "omega_pose_fd": omega,
                                "fd_start_stamp":self.pose["fd_start_stamp"],
                                "fd_mid_stamp":self.pose["fd_mid_stamp"]})
            try:
                self.logger.write("pose_raw", row)
            except Exception as exc:
                self.io_error = "pose_log: " + str(exc)

    def odom_callback(self, msg):
        now, wall = self.rospy.Time.now().to_sec(), time.monotonic()
        stamp, header, source = self.source_stamp(msg, now, sensor="odom")
        vel, cov = msg.twist.twist, msg.twist.covariance
        vx, vy, wz = vel.linear.x, vel.linear.y, vel.angular.z
        row = {"stamp": stamp, "header_stamp": header, "receipt_stamp": now, "receipt_wall": wall,
               "seq": msg.header.seq, "frame_id": msg.header.frame_id,
               "child_frame_id": msg.child_frame_id, "stamp_source": source, "valid": 0,
               "vx_raw": vx, "vy_raw": vy, "omega_z_raw": wz,
               "variance_vx": cov[0], "variance_vy": cov[7], "variance_omega_z": cov[35],
               "header_minus_receipt": header-now, "header_delay": NAN, "rejection_reason": ""}
        with self.lock:
            if self.closed:
                return
            # [MODIFIED V2.2] 新接收时刻不能把重复/倒退的旧反馈伪装成新数据。
            header_valid = finite(header) and header > 0
            reason, relative_delay = "", NAN
            if not finite(vx, vy, wz, stamp, now, wall):
                reason = "nonfinite_odometry"
            elif self.odom is not None and stamp <= self.odom["stamp"]:
                reason = "effective_stamp_not_increasing"
            elif header_valid and self.odom_last_header is not None and header <= self.odom_last_header:
                reason = "header_not_increasing"
            if header_valid:
                relative_delay = 0.0
                if self.odom_header_anchor is not None:
                    anchor_header, anchor_wall = self.odom_header_anchor
                    relative_delay = (wall-anchor_wall)-(header-anchor_header)
                row["header_delay"] = max(0.0, relative_delay)
                if (not reason and self.config["odom_stamp_mode"] == "receipt"
                        and relative_delay > self.config["feedback_timeout"]):
                    reason = "header_delay_exceeded"
            row["rejection_reason"] = reason
            if not reason:
                vcx = vx-wz*self.config["odom_center_offset_y"]
                vcy = vy+wz*self.config["odom_center_offset_x"]
                self.odom = {"vx": vcx, "vy": vcy, "omega": wz, "stamp": stamp,
                             "receipt": now, "wall": wall, "source": source,
                             "header_stamp": header, "header_delay": row["header_delay"]}
                if header_valid:
                    self.odom_last_header = header
                    if self.odom_header_anchor is None or relative_delay < 0.0:
                        self.odom_header_anchor = (header, wall)
                self.odom_history.append(dict(self.odom))
                row.update({"valid": 1, "vx_center": vcx, "vy_center": vcy})
            try:
                self.logger.write("odom_raw", row)
            except Exception as exc:
                self.io_error = "odom_log: " + str(exc)

    # [MODIFIED V2.2] 用选定的有效时间对齐速度；区间外只取近邻，并明确记录。
    def align_velocity(self, stamp, history):
        if not history:return None
        before=after=None
        for sample in history:
            if sample["stamp"]<=stamp:before=sample
            if sample["stamp"]>=stamp:
                after=sample
                break
        if before is not None and after is not None and after["stamp"]>before["stamp"]:
            fraction=(stamp-before["stamp"])/(after["stamp"]-before["stamp"])
            out={key:before[key]+fraction*(after[key]-before[key]) for key in ("vx","vy","omega")}
            out.update({"stamp":stamp,"alignment":"linear","before_stamp":before["stamp"],"after_stamp":after["stamp"]})
            return out
        sample=before if before is not None else after
        out=dict(sample)
        out.update({"alignment":"exact" if sample["stamp"]==stamp else "nearest",
                    "before_stamp":sample["stamp"],"after_stamp":sample["stamp"]})
        return out

    def snapshot(self, now):
        with self.lock:
            pose = dict(self.pose) if self.pose else None
            odom = dict(self.odom) if self.odom else None
            pose_fd, io_error = self.pose_fd, self.io_error
            odom_history=list(self.odom_history)
        extra, reasons = {}, []
        wall = time.monotonic()
        for name, sample in (("pose", pose), ("odom", odom)):
            if sample is None:
                reasons.append(name + "_missing")
                continue
            rxage, age = wall-sample["wall"], now-sample["stamp"]
            extra[name + "_rx_age"], extra[name + "_source_age"] = rxage, age
            if rxage > self.config["feedback_timeout"] or age > self.config["feedback_timeout"] or age < -0.05:
                reasons.append(name + "_stale_or_clock_mismatch")
        if io_error:
            reasons.append(io_error)
        if odom:
            extra.update({"odom_stamp": odom["stamp"], "omega_odom": odom["omega"], "odom_vy_center": odom["vy"],
                          "odom_stamp_source": odom["source"], "odom_header_stamp": odom["header_stamp"],
                          "odom_header_age": now-odom["header_stamp"],
                          "odom_header_minus_receipt": odom["header_stamp"]-odom["receipt"],
                          "odom_header_delay": odom["header_delay"]})
            # [MODIFIED V2.2] 按有效时间匹配已发布命令；receipt 模式未补偿未知传输延迟。
            for issued in reversed(self.command_history):
                if issued["stamp"]<odom["stamp"]:
                    extra.update({"feedback_cmd_stamp":issued["stamp"],"feedback_cmd_v":issued["v_cmd"],
                                  "feedback_cmd_omega":issued["omega_cmd"],"feedback_cmd_state":issued["state"],
                                  "omega_odom_minus_matched_cmd":odom["omega"]-issued["omega_cmd"],
                                  "speed_odom_minus_matched_cmd":odom["vx"]-issued["v_cmd"]})
                    break
        if pose:
            aligned=self.align_velocity(pose["stamp"],odom_history)
            pose["speed"] = aligned["vx"] if aligned else NAN
            pose["odom_stamp"] = aligned["stamp"] if aligned else NAN
            if aligned:
                extra.update({"pose_velocity_stamp":aligned["stamp"],"pose_velocity_alignment":aligned["alignment"],
                              "pose_velocity_before_stamp":aligned["before_stamp"],"pose_velocity_after_stamp":aligned["after_stamp"]})
            extra["omega_pose_fd"] = pose_fd
            extra["pose_odom_skew"] = pose["stamp"]-odom["stamp"] if odom else NAN
            if odom and abs(extra["pose_odom_skew"])>self.config["max_pose_odom_skew"]:
                reasons.append("pose_odom_skew_exceeded")
            cg,sg=math.cos(self.core.lambda_desired),math.sin(self.core.lambda_desired)
            vx,vy=pose.get("vx_fd",NAN),pose.get("vy_fd",NAN)
            extra.update({"pose_fd_start_stamp":pose.get("fd_start_stamp",NAN),"pose_fd_mid_stamp":pose.get("fd_mid_stamp",NAN),
                          "normal_speed_pose_fd":cg*vx+sg*vy,"lateral_speed_pose_fd":-sg*vx+cg*vy})
        return pose, extra, not reasons, ";".join(reasons)

    def record_command(self, stamp, row, reason=""):
        self.command_sequence+=1
        item={"stamp":stamp,"time":stamp-self.core.t0 if self.core.t0 is not None else NAN,
              "sequence":self.command_sequence,"control_stamp":row.get("stamp",NAN),
              "state":row["state"],"reason":reason,"v_cmd":row["v_cmd"],"omega_cmd":row["omega_cmd"]}
        for key in ("omega_raw","omega_filtered","omega_slew","omega_nominal","dist_omega","omega_requested","stop_override","force_zero"):
            item[key]=row.get(key,NAN)
        self.command_history.append(dict(item))
        self.logger.write("commands",item)
        return self.command_sequence

    def publish(self, row):
        command = self.Twist()
        command.linear.x, command.angular.z = row["v_cmd"], row["omega_cmd"]
        if not finite(command.linear.x, command.angular.z):
            raise ValueError("nonfinite_motion_command")
        issued_stamp=self.rospy.Time.now().to_sec()
        self.cmd_pub.publish(command)
        row["command_publish_stamp"]=issued_stamp
        row["command_sequence"]=self.record_command(issued_stamp,row,row.get("stop_reason","") or row.get("terminal_reason",""))
        self.state_pub.publish(row["state"])
        mapping = {"angular_vel": "omega_cmd", "speed_desired": "v_cmd", "sigma_actual": "sigma_actual_rad",
                   "sigma_desired": "sigma_f_rad", "lambda_actual": "lambda_actual_rad",
                   "lambda_error": "lambda_error_rad", "sigma_lambda": "sigma_lambda_rad",
                   "sigma_dot": "nu_sigma_rad_s", "yaw_actual": "yaw_actual_rad", "psi": "psi_rad"}
        degrees = {"sigma_actual", "sigma_desired", "lambda_actual", "lambda_error", "sigma_lambda", "sigma_dot", "yaw_actual", "psi"}
        for name, pub in self.pubs.items():
            value = row.get(mapping.get(name, name), NAN)
            # 不再把停用量伪装成 0；绘图节点可通过 state / NaN 识别。
            pub.publish(math.degrees(value) if name in degrees else value)

    def drain_events(self):
        while self.event_cursor < len(self.core.events):
            event = self.core.events[self.event_cursor]
            self.logger.event(event)
            # [ADDED V2.3] 原先只有一个合并错误；现在终端直接给出实测值及纠正方向。
            if event["event"] == "initial_readiness_check":
                self.rospy.loginfo("启动检查 | x=%.3f y=%.3f yaw=%.2f deg v=%.3f m/s | 助跑=%.3f m (要求 >=%.3f m) | 横向偏差=%.3f m | 航向误差=%.2f deg",
                                   event["x"],event["y"],event["yaw_deg"],event["speed"],
                                   event["runup_distance"],event["required_runup_distance"],
                                   event["start_lateral"],event["heading_error_deg"])
                for message in event["messages"]:
                    getattr(self.rospy,"logwarn",self.rospy.loginfo)("启动未通过：%s", message)
            if event["event"] in ("state_change", "abort", "task_start", "center_crossing_forward", "terminal_protection", "recovery_enter", "recovery_exit", "start_rejected"):
                self.rospy.loginfo("%s | t=%s | %s", event["event"], event["time"], event.get("reason", ""))
            if event["event"]=="task_start":
                plan=event["plan"]
                log=self.rospy.loginfo if plan["nominal_gain_conditions_met"] else getattr(self.rospy,"logwarn",self.rospy.loginfo)
                log("gain_policy=%s | K_s=%.6f | nominal gain conditions=%s | initial matching error=%.3f deg",
                    plan["gain_policy"],plan["K_s"],plan["nominal_gain_conditions_met"],math.degrees(plan["initial_matching_error_rad"]))
            self.event_cursor += 1

    def run(self):
        rate = self.rospy.Rate(self.config["control_hz"])
        try:
            while not self.rospy.is_shutdown() and self.core.state != "DONE" and not self.closed:
                with self.control_lock:
                    if self.closed:
                        break
                    now = self.rospy.Time.now().to_sec()
                    pose, extra, valid, reason = self.snapshot(now)
                    row = self.core.tick(now, pose, valid, reason, self.cmd_pub.get_num_connections() > 0)
                    row.update(extra)
                    row["yaw_actual_deg"] = math.degrees(row.get("yaw_actual_rad", NAN))
                    row["omega_odom_minus_cmd"] = row.get("omega_odom", NAN)-row["omega_cmd"]
                    self.publish(row)
                    self.logger.write("telemetry", row)
                    self.drain_events()
                rate.sleep()
        except self.rospy.ROSInterruptException:
            pass
        except Exception as exc:
            self.core.aborted = True
            self.core.stop_reason = "runtime_exception: " + repr(exc)
            self.rospy.logerr("运行异常，发送停车指令: %s", exc)
            raise
        finally:
            self.shutdown_hook()

    # [MODIFIED M5/M10] 任何退出都明确发送零命令；不把 Ctrl-C 记成成功。
    def shutdown_hook(self):
        with self.control_lock:
            with self.lock:
                if self.closed:
                    return
                self.closed = True
            for _ in range(3):
                try:
                    stamp=self.rospy.Time.now().to_sec()
                    self.cmd_pub.publish(self.Twist())
                    self.core.last_v_cmd=self.core.last_cmd_omega=0.0
                    self.record_command(stamp,{"stamp":stamp,"state":"SHUTDOWN","v_cmd":0.,"omega_cmd":0.,
                                               "stop_override":1,"force_zero":1},"shutdown_direct_zero")
                    time.sleep(0.02)
                except Exception:
                    pass
            if self.core.state != "DONE":
                self.core.aborted = True
                self.core.stop_reason = self.core.stop_reason or "interrupted_before_done"
            try:
                self.drain_events()
                self.logger.finish(self.core.summary())
                self.rospy.loginfo("日志目录: %s | 请返回压缩包: %s.zip", self.logger.directory, self.logger.directory)
            except Exception as exc:
                self.rospy.logerr("日志收尾异常，原始文件可能仍在目录 %s: %s", self.logger.directory, exc)


def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__)
        return
    if "--offline-check" in sys.argv:
        overrides={}
        for arg in sys.argv[1:]:
            if arg=="--offline-check":continue
            if not arg.startswith("_") or ":=" not in arg:
                raise SystemExit("离线参数格式：_参数名:=值，例如 _gain_policy:=bounded")
            key,value=arg[1:].split(":=",1)
            if key not in DEFAULTS:raise SystemExit("未知参数: "+key)
            default=DEFAULTS[key]
            if isinstance(default,bool):
                if value.lower() not in ("true","false","1","0"):raise SystemExit("布尔参数应为 true/false: "+key)
                overrides[key]=value.lower() in ("true","1")
            elif isinstance(default,(int,float)):overrides[key]=type(default)(value)
            else:overrides[key]=value
        core = GuidanceCore(overrides)
        plan = core.make_plan({"x": core.start_x, "y": core.start_y, "yaw": core.start_yaw})
        print(json.dumps(json_safe({"version": VERSION, "mode": "offline; no ROS or hardware", "config":core.config,"plan": plan}), ensure_ascii=False, indent=2))
        return
    try:
        import rospy
        from geometry_msgs.msg import PoseStamped, Twist
        from nav_msgs.msg import Odometry
        from std_msgs.msg import Float64, String
    except ImportError as exc:
        raise SystemExit("需要 ROS 1 的 Python 3 环境。离线可运行 --offline-check。原错误: " + str(exc))
    node = ImpactTimeControlGuidance(rospy, PoseStamped, Odometry, Twist, Float64, String)
    node.run()


if __name__ == "__main__":
    main()


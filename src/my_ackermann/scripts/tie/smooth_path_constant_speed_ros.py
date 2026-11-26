#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cubic Hermite path + Pure Pursuit: constant-speed ROS 1 comparison.

文件名：smooth_path_constant_speed_ros.py
    python3 smooth_path_constant_speed_ros.py --offline-check
    python3 smooth_path_constant_speed_ros.py _case_id:=CMP_H_N_pilot01 _inject_disturbance:=false _odom_stamp_mode:=receipt

设计起始线中心 (2,1.5) m、航向 -90 deg；门中心 (-1.5,1.5) m、门法向135 deg。
任务 T=20 s，计时区间内恒速指令 0.23 m/s。
车体中心摆在约 (2,1.80) m、航向 -90 deg，静止后启动；过起始线自动计时。

以用户上传的 smooth_path.py / smooth_path_disturbance.py 为控制基准。
修改标记：
[H-M1] 保留原三次 Hermite/Bezier 曲线生成、600 点弧长表、局部最近点搜索、
       Pure Pursuit、前视参数、最后 0.8 m 的航向混合项和 EMA(alpha=0.15)。
       H-ORIGINAL BEGIN/END 内的 11 个函数直接保留原计算。
[H-M2] 恒速比较所需修改：v0=vg=v_const，c_coeff=0，因此原速度函数输出恒速。
       路径目标长度改为 v_const*T=4.6 m；在原 scale 搜索范围内先粗搜索，
       再二分细化，避免 80 点粗搜索产生额外的长度/时间偏差。
       路径在车辆运动前从设计起点和设计航向生成；过线实测偏差单独记录。
       s_ref 仅是原跟踪函数保留的参考/诊断量，原 Pure Pursuit 不用它纠正进度。
[H-M3] 保留原航向保持条件：R<0.35 m 或 T-t<=1 s。触发周期仍输出原跟踪
       命令，随后按原逻辑把滤波记忆清零，下一周期进入航向保持，增益2。
       原指令链为 raw -> EMA -> +disturbance -> slew(2 rad/s^2) -> clip(3 rad/s)。
       预加速段原本 omega=0，本版仍保留，0.5 s 加速全部放在计时之前。
[H-M4] 用动捕源时间插值确定起始线/中心过门时刻；支持 odom receipt 时钟；
       保留新鲜度检测、原始头时间和异常直接停车。各阶段共享一个任务时钟。
[H-M5] 补齐原始定位/里程计、实际发布命令、滤波/限变化率/限幅残差、路径
       跟踪中间量、原末段切换事件和完整参考路径。所有角度以 rad 记录，
       带 _deg 的列除外。不适用的共同制导字段为 NaN。
[H-M6] 停止条件由原来的距目标5 cm改为实际中心过门后继续驶出0.30 m，
       再制动、确认停车并记录1 s。指标统一截止首次中心过门，不计驶出/制动。

默认无扰动。有扰动时，任务时钟 5<=t<=6 s 叠加 +0.5 rad/s，位置在 EMA 后、
限变化率和限幅之前，与用户原扰动版一致。全过程记录扰动请求及实际发布值。
--offline-check 不导入 ROS，不发送车辆命令，只检查参数、初始化与路径匹配。
日志：~/itacg_comparison_runs/hermite_cmp_v1_时间戳/ 和同名 zip。
zip 包含 metadata.json、summary.json、events.jsonl、telemetry.csv、pose_raw.csv、
odom_raw.csv、commands.csv、path_reference.csv、controller_used.py。
"""

import csv
import bisect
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


VERSION = "hermite-original-logged-v1.0"
NAN = float("nan")

# [H-M1/M2/M4] Original baseline tuning and common comparison recording options.
DEFAULTS = {'case_id': 'CMP_H_N_pilot01',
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
 'max_angular': 3.0,
 'max_yaw_accel': 2.0,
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
 'telemetry_prefix': '/hermite_path',
 'log_dir': '~/itacg_comparison_runs',
 'flush_interval': 0.5,
 'method': 'Hermite',
 'v_const': 0.23,
 'post_cross_distance': 0.3,
 'post_cross_timeout': 3.0,
 'runup_ramp_duration': 0.5,
 'clearance_enabled': False,
 'inject_disturbance': False,
 'dist_start_time': 5.0,
 'dist_duration': 1.0,
 'dist_omega_val': 0.5,
 'path_sample_num': 600,
 'bezier_scale_min': 0.25,
 'bezier_scale_max': 2.8,
 'bezier_search_num': 80,
 'path_length_tolerance': 1e-06,
 'path_refine_iterations': 50,
 'lookahead_base': 0.25,
 'lookahead_gain': 0.75,
 'lookahead_min': 0.3,
 'lookahead_max': 0.8,
 'heading_hold_gain': 2.0,
 'terminal_blind_R': 0.35,
 'terminal_blind_tgo': 1.0,
 'omega_filter_alpha': 0.15}


# [H-M4] Unknown names are rejected before motion.
REMOVED_PARAMETERS = {
    "cruise_speed": "恒速比较只设置 v_const",
    "terminal_speed": "恒速比较只设置 v_const",
    "distance_budget_factor": "恒速比较的路径长度固定为 v_const*T",
    "accel_duration": "加速放在计时前，使用 runup_ramp_duration",
    "distance_threshold": "统一按实际中心过门评价，过门后自动驶出再停车",
    "terminal_lock_R": "请使用原 baseline 的 terminal_blind_R",
    "terminal_heading_gain": "请使用原 baseline 的 heading_hold_gain",
    "runin_heading_gain": "原 baseline 助跑段角速度为0",
}


def validate_cli_parameters(argv):
    for arg in argv:
        if arg.startswith("_") and not arg.startswith("__") and ":=" in arg:
            key = arg[1:].split(":=", 1)[0]
            if key in REMOVED_PARAMETERS:
                raise ValueError("参数名不适用于本版: _%s. %s" % (key, REMOVED_PARAMETERS[key]))
            if key not in DEFAULTS:
                raise ValueError("未知私有参数: _" + key)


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
        # [H-M1/M2] Original control state; the path is generated before vehicle motion.
        self.path_sample_num = int(self.path_sample_num)
        self.bezier_search_num = int(self.bezier_search_num)
        self.path_refine_iterations = int(self.path_refine_iterations)
        self.current_x, self.current_y, self.current_yaw = self.start_x, self.start_y, self.start_yaw
        self.filtered_omega = 0.0
        self.nearest_idx_last = 0
        self.locked_yaw = self.lambda_desired
        self.pending_heading_hold = None
        self.path_x, self.path_y, self.path_yaw, self.path_s = [], [], [], []
        self.path_len = 0.0
        self.c_coeff = 0.0
        self.plan_path()

    def validate_config(self):
        # [H-M2/M4] Reject unsupported/invalid settings before constructing ROS publishers.
        for key,value in self.config.items():
            if key not in DEFAULTS:raise ValueError("未知参数: "+key)
            if isinstance(value,(int,float)) and not math.isfinite(value):
                raise ValueError("参数不是有限数: "+key)
        positive = ("control_hz","desired_impact_time","v_min","v_max","v_const","a_f","a_b",
                    "max_angular","max_yaw_accel","feedback_timeout","max_control_gap",
                    "brake_timeout","task_overtime","runup_timeout","wait_feedback_timeout",
                    "flush_interval","max_event_interpolation_gap","max_pose_odom_skew",
                    "post_cross_distance","post_cross_timeout","runup_ramp_duration","dist_duration",
                    "bezier_scale_min","bezier_scale_max","path_length_tolerance","lookahead_base",
                    "lookahead_min","lookahead_max","heading_hold_gain","terminal_blind_R",
                    "terminal_blind_tgo")
        for name in positive:
            if not finite(getattr(self,name)) or getattr(self,name)<=0:
                raise ValueError("参数必须为正: "+name)
        for name,minimum in (("path_sample_num",101),("bezier_search_num",2),("path_refine_iterations",1)):
            value=getattr(self,name)
            if isinstance(value,bool) or int(value)!=value or value<minimum:
                raise ValueError("参数必须为足够大的整数: "+name)
        if not self.v_min<=self.v_const<=self.v_max:raise ValueError("恒速不在速度限值内")
        if not 0<self.omega_filter_alpha<=1:raise ValueError("omega_filter_alpha 应在(0,1]内")
        if self.bezier_scale_max<=self.bezier_scale_min:raise ValueError("scale 搜索上下界无效")
        if self.lookahead_max<self.lookahead_min:raise ValueError("前视上下界无效")
        if self.odom_stamp_mode not in ("receipt","header"):
            raise ValueError("odom_stamp_mode 应为 receipt 或 header")
        if self.runup_ramp_duration<self.v_const/self.a_f-1e-9:
            raise ValueError("预加速斜坡超过a_f，请增大runup_ramp_duration")
        if self.dist_start_time<0 or self.dist_start_time+self.dist_duration>self.desired_impact_time:
            raise ValueError("扰动区间必须在[0,T]内")
        for name in ("lateral_margin","rear_clearance_extra","rear_clearance_hold","post_stop_record",
                     "start_speed_settle","stop_confirm_hold","start_lateral_tolerance",
                     "start_heading_tolerance_deg","start_speed_tolerance","runup_distance_margin",
                     "lookahead_gain"):
            if getattr(self,name)<0:raise ValueError("参数不能为负: "+name)
        if self.clearance_enabled:
            if min(self.gate_width,self.vehicle_half_length,self.vehicle_half_width)<=0:
                raise ValueError("净空诊断需填写实测门宽/车体半长/半宽")
            if self.gate_width<=2*(self.vehicle_half_width+self.lateral_margin):
                raise ValueError("门宽不足以容纳车体及裕度")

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

    def plan_path(self):
        # [H-M2] Same one-parameter cubic family; match length to the constant-speed budget.
        # Anchoring at the designed start lets all optimization finish before the run-in.
        self.current_x,self.current_y,self.current_yaw=self.start_x,self.start_y,self.start_yaw
        target=self.v_const*self.desired_impact_time
        chord=math.hypot(self.target_x-self.start_x,self.target_y-self.start_y)
        if target<chord-1e-9:raise ValueError("v_const*T 小于起终点直线距离")
        samples=[]
        for i in range(self.bezier_search_num):
            scale=self.bezier_scale_min+(self.bezier_scale_max-self.bezier_scale_min)*i/(self.bezier_search_num-1)
            path=self.generate_bezier_path(scale)
            if not finite(path[-1]):raise ValueError("参考路径长度非有限")
            samples.append((scale,path))
        best_scale,best=min(samples,key=lambda q:abs(q[1][-1]-target))
        brackets=[(a,b) for a,b in zip(samples,samples[1:])
                  if (a[1][-1]-target)*(b[1][-1]-target)<=0]
        if abs(best[-1]-target)>self.path_length_tolerance:
            if not brackets:raise ValueError("原scale搜索范围内找不到长度v_const*T的路径")
            lower,upper=min(brackets,key=lambda pair:abs(.5*(pair[0][0]+pair[1][0])-best_scale))
            lo,hi=lower[0],upper[0]
            flo=lower[1][-1]-target
            for _ in range(self.path_refine_iterations):
                mid=.5*(lo+hi)
                path=self.generate_bezier_path(mid)
                error=path[-1]-target
                if abs(error)<abs(best[-1]-target):best_scale,best=mid,path
                if abs(error)<=self.path_length_tolerance:break
                if flo*error<=0:hi=mid
                else:lo,flo=mid,error
        if abs(best[-1]-target)>self.path_length_tolerance:
            raise ValueError("路径弧长细化未达到设定精度")
        self.path_x,self.path_y,self.path_yaw,self.path_s,self.path_len=best
        self.path_scale=best_scale
        self.nearest_idx_last=0
        self.c_coeff=0.0
        tangent=max(.25,best_scale*chord)
        self.path_control_points=[(self.start_x,self.start_y),
            (self.start_x+tangent*math.cos(self.start_yaw),self.start_y+tangent*math.sin(self.start_yaw)),
            (self.target_x-tangent*math.cos(self.lambda_desired),self.target_y-tangent*math.sin(self.lambda_desired)),
            (self.target_x,self.target_y)]
        self.reference_plan={"controller":"Cubic Hermite path + original Pure Pursuit",
            "T_guidance":self.desired_impact_time,"v_const":self.v_const,
            "target_path_length_m":target,"reference_length_m":self.path_len,
            "reference_travel_time_s":self.path_len/self.v_const,
            "length_error_m":self.path_len-target,"scale":self.path_scale,
            "tangent_length_m":tangent,"control_points":self.path_control_points,
            "path_samples":self.path_sample_num,"c_coeff":0.0,
            "planned_start":[self.start_x,self.start_y,self.start_yaw],
            "terminal_blind_R":self.terminal_blind_R,"terminal_blind_tgo":self.terminal_blind_tgo,
            "heading_hold_gain":self.heading_hold_gain,"omega_filter_alpha":self.omega_filter_alpha,
            "reference_note":"fixed designed-start path; s_ref is diagnostic, not a progress feedback input"}

    def make_plan(self,p):
        # [H-M2/M4] Do not recompute a path while crossing the start line.
        return dict(self.reference_plan,initial_pose=dict(p))

    def schedule(self,t):
        # [H-M2] Original speed polynomial has v0=vg and c_coeff=0.
        return self.speed_and_reference_s(t)[0],NAN,NAN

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
    # [H-M4] 只用新鲜源时间对应的相邻样本确认起点和首次正向门线穿越。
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
                        self.event("post_cross_extension", now, score_end_stamp=ev["stamp"],
                                   distance_m=self.post_cross_distance,
                                   heading_gain=self.heading_hold_gain)
            elif ga["e_parallel"]<=0<gb["e_parallel"]:
                self.pose_event(a,p,now,"center_crossing_reverse",key="e_parallel")
            target=self.t0+self.desired_impact_time
            if self.terminal_snapshot is None and a["stamp"]<=target<=p["stamp"]:
                ev=self.pose_event(a,p,now,"prescribed_time_T",fraction=(target-a["stamp"])/(p["stamp"]-a["stamp"]))
                if ev["event_valid"]:
                    self.terminal_snapshot=ev
        self.previous_pose=dict(p)

    def guidance_command(self,p,vr,sr,kt,dt,row):
        # [H-M1/M5] Call the original tracker exactly once, retaining its EMA state.
        self.current_x,self.current_y,self.current_yaw=p["x"],p["y"],p["yaw"]
        v,s_ref=self.speed_and_reference_s(row["stamp"]-self.t0)
        filtered,raw,kappa,alpha,e_y,s_near,yaw_ref,bearing=self.pure_pursuit_control(v,s_ref)
        if not finite(filtered,raw,kappa,alpha,e_y,s_near,yaw_ref,bearing):
            raise ValueError("nonfinite_hermite_tracking")
        lookahead=self.sat(self.lookahead_base+self.lookahead_gain*v,self.lookahead_min,self.lookahead_max)
        s_look=min(self.path_len,s_near+lookahead)
        x_look,y_look,_=self.path_at_s(s_look)
        remain=self.path_len-s_near
        weight=self.sat((.80-remain)/.80,0.,1.) if remain<.80 else 0.
        row.update({"guidance_valid":1,"path_phase":"pure_pursuit","path_length":self.path_len,
            "path_s_ref":s_ref,"path_s_near":s_near,"path_progress_error":s_near-s_ref,
            "path_lateral_error":e_y,"curvature_cmd":kappa,"pp_alpha_rad":alpha,
            "pp_bearing_rad":bearing,"path_yaw_ref_rad":yaw_ref,"path_nearest_index":self.nearest_idx_last,
            "lookahead_m":lookahead,"path_s_look":s_look,"lookahead_x":x_look,"lookahead_y":y_look,
            "heading_blend_weight":weight,"omega_pursuit_raw":v*kappa,
            "omega_heading_blend_raw":raw-v*kappa,"heading_target_rad":bearing})
        return raw

    def heading_hold_command(self,p):
        # [H-M3] Direct transcription of the original STATE_HOLD computation.
        error=self.normalize_angle(self.locked_yaw-p["yaw"])
        raw=self.heading_hold_gain*error
        self.filtered_omega=self.omega_filter_alpha*raw+(1.-self.omega_filter_alpha)*self.filtered_omega
        return raw

    def heading_hold_diagnostics(self,p,t,row):
        # [H-M5] Read-only closest-point diagnostics after native path tracking has stopped.
        idx=min(range(len(self.path_x)),key=lambda i:(p["x"]-self.path_x[i])**2+(p["y"]-self.path_y[i])**2)
        s_near=self.path_s[idx]
        dx,dy=p["x"]-self.path_x[idx],p["y"]-self.path_y[idx]
        yaw=self.path_yaw[idx]
        s_ref=self.speed_and_reference_s(t)[1]
        row.update({"path_phase":"heading_hold","path_length":self.path_len,
            "path_s_ref":s_ref,"path_s_near":s_near,"path_progress_error":s_near-s_ref,
            "path_nearest_index":idx,"path_lateral_error":-math.sin(yaw)*dx+math.cos(yaw)*dy,
            "heading_target_rad":self.locked_yaw})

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
        state_before_pose = self.state
        if p is not None and feedback_ok:
            self.process_pose(p, now)
        # [H-M3/M3] Preserve the original run-in output on the detection cycle.
        start_detected_this_cycle = state_before_pose == "RUN_UP" and self.state == "GUIDANCE"
        # [H-M3] Original terminal hold begins on the cycle after its trigger.
        if self.pending_heading_hold is not None and self.state=="GUIDANCE":
            decision=self.pending_heading_hold
            self.pending_heading_hold=None
            self.terminal_reason="original_hermite_heading_hold"
            self.terminal_activation_stamp=now
            self.event("terminal_protection",now,reason=self.terminal_reason,
                       decision_stamp=decision["stamp"],R=decision["R"],tgo=decision["tgo"])
            self.transition("TERMINAL_PASS",now,self.terminal_reason)
        t = now-self.t0 if self.t0 is not None else NAN
        if self.t0 is not None:
            vr, sr, kt = self.schedule(t)
            row.update({"time": t, "t0": self.t0, "tgo": self.desired_impact_time-t,
                        "v_r": vr, "S_r": sr, "K_t": kt,
                        "schedule_valid": int(0 <= t <= self.desired_impact_time),
                        "pose_time": p["stamp"]-self.t0 if p else NAN})
            if p is not None:
                # 与 pose 同时刻的参考速度，避免把控制时刻误差当作速度失配。
                tp=p["stamp"]-self.t0
                if 0<=tp<=self.desired_impact_time:
                    vr_pose=self.schedule(tp)[0]
                    row.update({"v_r_at_pose":vr_pose,"speed_mismatch_at_pose":p["speed"]-vr_pose})
            if self.state in ("GUIDANCE","TERMINAL_PASS") and t > self.desired_impact_time+self.task_overtime:
                self.abort(now, "passage_timeout")
        # [H-M6] 停车与计分分开：指标截止中心过线，继续驶出后再制动。
        if self.state=="POST_CROSS":
            elapsed=now-self.first_crossing["stamp"]
            if -g["e_parallel"]>=self.post_cross_distance:
                self.begin_brake(now,"post_cross_distance_reached")
            elif elapsed>self.post_cross_timeout:
                self.abort(now,"post_cross_timeout")
        v, raw = 0.0, 0.0
        mode = "RUN_UP" if start_detected_this_cycle else self.state
        if mode == "RUN_UP":
            v = self.v_const*clip((now-self.runup_time)/self.runup_ramp_duration,0.0,1.0)
            raw = 0.0  # [H-M3] Original straight pre-acceleration; no added heading loop.
            row["heading_target_rad"] = self.start_yaw
        elif mode == "GUIDANCE":
            v = vr
            try:
                raw = self.guidance_command(p, vr, sr, kt, dt, row)
            except (ValueError, RuntimeError) as exc:
                self.abort(now,"hermite_guidance_invalid: "+str(exc))
                v,raw=0.0,0.0
        elif mode in ("TERMINAL_PASS","POST_CROSS"):
            v=self.v_const
            raw=self.heading_hold_command(p)
            self.heading_hold_diagnostics(p,t,row)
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
        # [H-M3] EMA is already evaluated once in the original tracker/hold computation.
        filtered=self.filtered_omega if mode in ("GUIDANCE","TERMINAL_PASS","POST_CROSS") else raw
        disturbance=self.dist_omega_val if (self.inject_disturbance and mode in ("GUIDANCE","TERMINAL_PASS")
            and self.dist_start_time<=t<=self.dist_start_time+self.dist_duration) else 0.0
        requested = filtered + disturbance
        slew = self.slew_limit(requested, self.last_cmd_omega, self.max_yaw_accel, dt)
        cmd = clip(slew, -self.max_angular, self.max_angular)
        zero_override = self.force_zero or self.state in ("WAIT_READY", "POST_STOP", "DONE") or (self.state == "BRAKE" and v <= 1e-9)
        if zero_override:
            v, cmd = 0.0, 0.0
        self.last_v_cmd, self.last_cmd_omega = v, cmd
        if self.aborted or self.state in ("BRAKE", "POST_STOP", "DONE"):
            mode = self.state
        row.update({"state": mode, "controller_state": self.state, "terminal_reason": self.terminal_reason,
                    "stop_reason": self.stop_reason, "aborted": int(self.aborted),
                    "v_cmd": v, "omega_raw": raw, "omega_filtered": filtered,
                    "omega_slew": slew, "omega_cmd": cmd,
                    "omega_nominal": filtered, "dist_omega": disturbance,
                    "omega_requested": requested, "omega_filter_residual": filtered-raw,
                    "omega_slew_residual": slew-requested,
                    "omega_saturation_residual": clip(slew, -self.max_angular, self.max_angular)-slew,
                    "omega_stop_override_residual": cmd-clip(slew, -self.max_angular, self.max_angular),
                    "stop_override": int(zero_override), "stop_confirmed": int(self.stop_confirmed),
                    "force_zero":int(self.force_zero),"invalid_event_count":self.invalid_event_count})
        if self.t0 is not None:
            row["e_v"] = row.get("speed_actual",NAN)-self.v_const
            row["protection_active"] = int(mode in ("TERMINAL_PASS","POST_CROSS"))
        # [H-M3] Keep this cycle's filtered output, then reset memory as in original STATE_TRACK.
        if mode=="GUIDANCE" and not self.aborted:
            R=row["relative_dist"]
            tgo=self.desired_impact_time-t
            if R<self.terminal_blind_R or tgo<=self.terminal_blind_tgo:
                self.pending_heading_hold={"stamp":now,"R":R,"tgo":tgo}
                self.locked_yaw=self.lambda_desired
                self.filtered_omega=0.0
                self.event("native_heading_hold_decision",now,R=R,tgo=tgo,
                           reason="apply_original_hold_next_cycle",filter_memory_reset=True)
        if p is not None:
            los=math.atan2(self.target_y-p["y"],self.target_x-p["x"])
            row.update({"lambda_actual_rad":los,"lambda_error_rad":wrap(los-self.lambda_desired),
                        "sigma_actual_rad":wrap(p["yaw"]-los),"path_length":self.path_len})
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
                "clearance_enabled":self.clearance_enabled,
                "center_crossing_clearance_margin":crossing["geometry"]["clearance_margin"] if crossing else NAN,
                "clearance_condition_at_crossing":bool(crossing["geometry"]["clearance_margin"]>0) if crossing and self.clearance_enabled else None,
                "note":"完成标志指有效过线和停车记录；不代表零时间误差。未启用实测尺寸时不报告净空。"}


    # [H-ORIGINAL BEGIN] 11 original geometry/schedule/tracking functions.
    def sat(self, x, xmin, xmax):
        return max(xmin, min(xmax, x))


    def slew_limit(self, x, x_last, rate, dt):
        return x_last + self.sat(x - x_last, -rate * dt, rate * dt)


    def normalize_angle(self, angle):
        return (angle + math.pi) % (2.0 * math.pi) - math.pi


    def get_line_of_sight_angle(self):
        return math.atan2(self.target_y - self.current_y,
                          self.target_x - self.current_x)


    def bezier_point(self, u, p0, p1, p2, p3):
        a = (1.0 - u) ** 3
        b = 3.0 * (1.0 - u) ** 2 * u
        c = 3.0 * (1.0 - u) * u ** 2
        d = u ** 3

        x = a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0]
        y = a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]
        return x, y


    def bezier_derivative(self, u, p0, p1, p2, p3):
        dx = (3.0 * (1.0 - u) ** 2 * (p1[0] - p0[0])
              + 6.0 * (1.0 - u) * u * (p2[0] - p1[0])
              + 3.0 * u ** 2 * (p3[0] - p2[0]))
        dy = (3.0 * (1.0 - u) ** 2 * (p1[1] - p0[1])
              + 6.0 * (1.0 - u) * u * (p2[1] - p1[1])
              + 3.0 * u ** 2 * (p3[1] - p2[1]))
        return dx, dy


    def generate_bezier_path(self, scale):
        x0, y0, th0 = self.current_x, self.current_y, self.current_yaw
        xg, yg, thg = self.target_x, self.target_y, self.lambda_desired

        R0 = math.hypot(xg - x0, yg - y0)
        tangent_len = max(0.25, scale * R0)

        p0 = (x0, y0)
        p3 = (xg, yg)
        p1 = (x0 + tangent_len * math.cos(th0),
              y0 + tangent_len * math.sin(th0))
        p2 = (xg - tangent_len * math.cos(thg),
              yg - tangent_len * math.sin(thg))

        xs, ys, yaws, ss = [], [], [], [0.0]
        last_x, last_y = None, None

        for i in range(self.path_sample_num):
            u = i / float(self.path_sample_num - 1)
            x, y = self.bezier_point(u, p0, p1, p2, p3)
            dx, dy = self.bezier_derivative(u, p0, p1, p2, p3)
            yaw = math.atan2(dy, dx)

            xs.append(x)
            ys.append(y)
            yaws.append(yaw)

            if i > 0:
                ss.append(ss[-1] + math.hypot(x - last_x, y - last_y))

            last_x, last_y = x, y

        return xs, ys, yaws, ss, ss[-1]


    def speed_and_reference_s(self, t):
        s = self.sat(t / self.desired_impact_time, 0.0, 1.0)

        b = 3.0 * s ** 2 - 2.0 * s ** 3
        bc = s ** 2 * (1.0 - s) ** 2

        V = (self.cruise_speed
             + (self.terminal_speed - self.cruise_speed) * b
             + self.c_coeff * bc)

        F_s = (self.cruise_speed * s
               + (self.terminal_speed - self.cruise_speed)
               * (s ** 3 - 0.5 * s ** 4)
               + self.c_coeff
               * (s ** 3 / 3.0 - 0.5 * s ** 4 + s ** 5 / 5.0))

        s_ref = self.desired_impact_time * F_s
        return self.sat(V, self.v_min, self.v_max), self.sat(s_ref, 0.0, self.path_len)


    def path_at_s(self, s_query):
        s_query = self.sat(s_query, 0.0, self.path_len)
        idx = bisect.bisect_left(self.path_s, s_query)

        if idx <= 0:
            return self.path_x[0], self.path_y[0], self.path_yaw[0]
        if idx >= len(self.path_s):
            return self.path_x[-1], self.path_y[-1], self.path_yaw[-1]

        s0, s1 = self.path_s[idx - 1], self.path_s[idx]
        r = 0.0 if s1 <= s0 else (s_query - s0) / (s1 - s0)

        x = self.path_x[idx - 1] + r * (self.path_x[idx] - self.path_x[idx - 1])
        y = self.path_y[idx - 1] + r * (self.path_y[idx] - self.path_y[idx - 1])
        yaw = self.path_yaw[idx - 1]

        return x, y, yaw


    def nearest_path_index(self):
        start = max(0, self.nearest_idx_last - 30)
        end = min(len(self.path_x), self.nearest_idx_last + 180)

        best_i = start
        best_d2 = 1e18

        for i in range(start, end):
            dx = self.current_x - self.path_x[i]
            dy = self.current_y - self.path_y[i]
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_i = i

        self.nearest_idx_last = best_i
        return best_i, math.sqrt(best_d2)


    def pure_pursuit_control(self, V_cmd, s_ref):
        idx, _ = self.nearest_path_index()
        s_near = self.path_s[idx]

        Ld = self.sat(self.lookahead_base + self.lookahead_gain * V_cmd,
                      self.lookahead_min, self.lookahead_max)

        s_look = min(self.path_len, s_near + Ld)
        xL, yL, yaw_ref = self.path_at_s(s_look)

        bearing = math.atan2(yL - self.current_y, xL - self.current_x)
        alpha = self.normalize_angle(bearing - self.current_yaw)

        Ld_actual = max(0.15, math.hypot(xL - self.current_x, yL - self.current_y))
        kappa = 2.0 * math.sin(alpha) / Ld_actual

        omega_raw = V_cmd * kappa

        # 终段稍微加一点航向收敛，保证通过角更稳定
        remain_s = self.path_len - s_near
        if remain_s < 0.80:
            w = self.sat((0.80 - remain_s) / 0.80, 0.0, 1.0)
            heading_err = self.normalize_angle(self.lambda_desired - self.current_yaw)
            omega_raw += w * self.heading_hold_gain * heading_err

        self.filtered_omega = (
            self.omega_filter_alpha * omega_raw
            + (1.0 - self.omega_filter_alpha) * self.filtered_omega
        )

        # 横向误差，左正右负
        xN, yN, yawN = self.path_x[idx], self.path_y[idx], self.path_yaw[idx]
        dx = self.current_x - xN
        dy = self.current_y - yN
        e_y = -math.sin(yawN) * dx + math.cos(yawN) * dy

        return self.filtered_omega, omega_raw, kappa, alpha, e_y, s_near, yaw_ref, bearing

    # [H-ORIGINAL END]


TELEMETRY_FIELDS = """stamp time t0 pose_stamp pose_time odom_stamp
pose_rx_age odom_rx_age pose_source_age odom_source_age pose_odom_skew
dt state controller_state terminal_reason stop_reason aborted feedback_valid feedback_reason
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
# [H-M5] Method-specific original tracking values and explicit observation-only diagnostics.
TELEMETRY_FIELDS += "path_length path_s_ref path_s_near path_progress_error path_lateral_error curvature_cmd pp_alpha_rad pp_bearing_rad path_yaw_ref_rad path_nearest_index lookahead_m path_s_look lookahead_x lookahead_y heading_blend_weight omega_pursuit_raw omega_heading_blend_raw path_phase".split()
COMMAND_FIELDS += "omega_nominal dist_omega omega_requested".split()



# [H-M5] 采样/指令积分的窗口明确限定为首次有效中心过线之前。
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
    valid=[r for r in telemetry if number(r,"guidance_valid")==1 and t0<=number(r,"stamp")<=end]
    return {"available":True,"window":"actual source/publication timestamps [t0,first center crossing]",
            "omega_cmd_peak_radps":peak,"J_omega_cmd_rad2_per_s":effort,
            "L_mocap_polyline_m":length,"command_coverage_s":duration,
            "pose_coverage_s":pose_coverage,"max_pose_gap_s":max_gap,
            "hermite_guidance_diagnostics":{
                "reference_length_m":summary["plan"]["reference_length_m"],
                "max_abs_path_lateral_error_m":max((abs(number(r,"path_lateral_error")) for r in valid),default=NAN),
                "max_abs_progress_error_m":max((abs(number(r,"path_progress_error")) for r in valid),default=NAN),
                "max_abs_omega_raw_radps":max((abs(number(r,"omega_raw")) for r in valid),default=NAN),
                "max_abs_filter_residual_radps":max((abs(number(r,"omega_filter_residual")) for r in valid),default=NAN),
                "max_abs_slew_residual_radps":max((abs(number(r,"omega_slew_residual")) for r in valid),default=NAN)},
            "budget_note":"Original Pure Pursuit and native heading hold retained. Raw/EMA/disturbance/slew/saturation are logged; inactive common half-angle/Recovery fields remain NaN."}




class RunLogger:
    """原始回调数据和控制周期数据分开；只写本次运行自己的目录。"""

    def __init__(self, config):
        root = os.path.abspath(os.path.expanduser(config["log_dir"]))
        name = datetime.now().strftime("hermite_cmp_v1_%Y%m%d_%H%M%S_%f") + "_" + str(os.getpid())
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
            "odom_convention": "twist axes assumed body aligned; v_center=(vx-wz*offset_y,vy+wz*offset_x); speed_actual=hypot(vx_center,vy_center) as in original",
            "omega_odom_status": "driver-provided feedback; independent physical measurement not verified",
            "pose_fd_status": "unfiltered numerical derivative for diagnosis only; not a certified disturbance bound",
            "fd_timestamp": "finite-difference velocities and yaw rates represent [fd_start_stamp,stamp], centered at fd_mid_stamp",
            "budget_scope": "Original Pure Pursuit fields apply in guidance_valid=1; native hold has its own path_phase; inactive common fields remain NaN",
            "schedule_scope": "Timing is encoded in L=v_const*T. The unchanged speed polynomial has v0=vg and c=0. s_ref is diagnostic and is not used as progress feedback by the original Pure Pursuit",
            "disturbance_pipeline": "original disturbed baseline: raw -> EMA(alpha=0.15) -> +dist_omega -> slew -> clip; active command-mode disturbance only before center crossing",
            "restored_control": "11 original functions retained; cubic family, original nearest-index search, Pure Pursuit, 0.8m heading blend, EMA and native heading hold retained",
            "original_controller_sha256": 'dd153f5b7f18ff54252b1ced4fb51f5095e9999b54d8e4e90ab3a92d7dd39195',
            "original_disturbed_controller_sha256": '7ea9ac478ff578c4daee385c62ec74026c8d3ffaf2693500771b1af940197c94',
            "intentional_clock_fix": "original started the task clock before the 0.2s ramp; the new 0.5s run-in is outside the task clock, which starts at the interpolated mocap source-time start crossing",
            "post_crossing_extension": "original baseline stopped within 5cm of the gate point; updated scoring continues to actual center crossing, then an unscored 0.30m extension with native heading hold precedes braking",
            "pre_crossing_controller": "original Pure Pursuit until R<terminal_blind_R or T-t<=terminal_blind_tgo; original hold follows on the next cycle with filter memory reset at the decision",
            "source_guidance": ["user-uploaded smooth_path.py", "user-uploaded smooth_path_disturbance.py; same tracking math, disturbance added after EMA"],
            "hermite_reference_convention": "fixed designed-start endpoint headings with common tangent scale; original 600-point table; original 80 scale samples plus bracketed refinement to L=v*T",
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
            "filter_convention": "Original EMA state is evaluated exactly once in Pure Pursuit or native hold; omega_filter_residual=omega_filtered-omega_raw; disturbance is added after EMA",
            "nominal_design_flags": "plan matches sampled cubic path length to v*T before run-in; this geometry check does not guarantee physical tracking or crossing",
            "nominal_reference": "Hermite-equivalent cubic recorded by four Bezier control points, scale, length and path_reference.csv; original local closest point and lookahead diagnostics are recorded during tracking",
            "event_state": "events.state is the controller state at detection; align commands.csv to the event source stamp for issued-control mode",
            "geometry_status": "disabled by default; explicit measured dimensions required when enabled; center-crossing snapshot only",
            "startup_check": "initial_readiness_check event and summary.initial_readiness retain measured pose/speed, thresholds and every failed item; common comparison thresholds",
            "telemetry_fields": TELEMETRY_FIELDS,
        }
        self.config=dict(config)
        self.write_json("metadata.json", self.metadata)

    def write_reference(self,core):
        # [H-M5] Generated reference, separate from all measured streams.
        with open(os.path.join(self.directory,"path_reference.csv"),"w",newline="",encoding="utf-8") as handle:
            writer=csv.writer(handle)
            writer.writerow(["index","u","x_m","y_m","yaw_rad","s_m"])
            for i,(x,y,yaw,s) in enumerate(zip(core.path_x,core.path_y,core.path_yaw,core.path_s)):
                writer.writerow([i,i/(core.path_sample_num-1),x,y,yaw,s])
        self.metadata["reference_plan"]=dict(core.reference_plan)
        self.write_json("metadata.json",self.metadata)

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
            # [H-M5] 使用已落盘的原始源时间/实际发布命令计算 [t0,tf]。
            try:
                summary["analysis_until_first_crossing"]=analyze_recorded_run(self.directory,summary,self.config)
            except Exception as exc:
                summary["postprocess_error"]=repr(exc)
            self.write_json("summary.json", summary)
            with zipfile.ZipFile(self.directory + ".zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for filename in ("metadata.json", "summary.json", "events.jsonl", "telemetry.csv",
                                 "pose_raw.csv", "odom_raw.csv", "commands.csv", "path_reference.csv", "controller_used.py"):
                    path=os.path.join(self.directory,filename)
                    if os.path.isfile(path):archive.write(path,arcname=filename)


class HermitePathGuidance:
    """[MODIFIED] ROS 适配层；回调保存原始测量，控制循环使用加锁快照。"""

    def __init__(self, rospy, PoseStamped, Odometry, Twist, Float64, String):
        self.rospy, self.Twist = rospy, Twist
        rospy.init_node("hermite_path_guidance", anonymous=True)
        # [H-M4] Reject obsolete rewrite parameters before publishers are created.
        for key, explanation in REMOVED_PARAMETERS.items():
            if rospy.get_param("~" + key, None) is not None:
                raise ValueError("参数名不适用于本版: " + key + "; " + explanation)
        config = {key: rospy.get_param("~" + key, value) for key, value in DEFAULTS.items()}
        self.core = GuidanceCore(config)
        self.logger = RunLogger(config)
        self.logger.write_reference(self.core)  # [H-M5] Before the vehicle can move.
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
        names=("angular_vel","relative_dist","tgo","speed_desired","speed_actual",
               "omega_raw","omega_filtered","omega_cmd","yaw_actual","e_parallel","e_perp","psi",
               "omega_odom","path_length","path_s_ref","path_s_near","path_progress_error",
               "path_lateral_error","curvature_cmd","pp_alpha_rad","heading_blend_weight")
        self.pubs = {name: rospy.Publisher(config["telemetry_prefix"] + "/" + name, Float64, queue_size=10) for name in names}
        self.pose_sub = rospy.Subscriber(config["pose_topic"], PoseStamped, self.pose_callback, queue_size=100)
        self.odom_sub = rospy.Subscriber(config["odom_topic"], Odometry, self.odom_callback, queue_size=100)
        rospy.on_shutdown(self.shutdown_hook)
        rospy.loginfo("%s | 日志: %s | 等待新鲜定位/里程计及 cmd_vel 订阅者", VERSION, self.logger.directory)
        rospy.loginfo("起点=(%.3f, %.3f), yaw=%.1f deg, T=%.2f s, v0=%.2f, vg=%.2f; 过起始线计时", config["start_x"], config["start_y"], config["start_yaw_deg"], config["desired_impact_time"], config["v_const"], config["v_const"])
        rospy.loginfo("里程计时间模式=%s；原始头时间仍记录；动捕过线计时不变", config["odom_stamp_mode"])
        rospy.loginfo("Hermite + 原Pure Pursuit | L=%.6f m scale=%.9f | EMA=%.2f | hold R<%.2f m or tgo<=%.2f s, gain=%.2f",
                      self.core.path_len,self.core.path_scale,config["omega_filter_alpha"],
                      config["terminal_blind_R"],config["terminal_blind_tgo"],config["heading_hold_gain"])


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
                                  "speed_odom_minus_matched_cmd":math.hypot(odom["vx"],odom["vy"])-issued["v_cmd"]})
                    break
        if pose:
            aligned=self.align_velocity(pose["stamp"],odom_history)
            pose["speed"] = math.hypot(aligned["vx"], aligned["vy"]) if aligned else NAN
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
            if event["event"] in ("state_change", "abort", "task_start", "center_crossing_forward", "native_heading_hold_decision", "terminal_protection", "post_cross_extension", "start_rejected"):
                self.rospy.loginfo("%s | t=%s | %s", event["event"], event["time"], event.get("reason", ""))
            if event["event"]=="task_start":
                plan=event["plan"]
                self.rospy.loginfo("Hermite | T=%.3f | L=%.6f m | length/v=%.6f s | scale=%.9f",
                    plan["T_guidance"],plan["reference_length_m"],plan["reference_travel_time_s"],plan["scale"])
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
    try:
        validate_cli_parameters(sys.argv[1:])
    except ValueError as exc:
        raise SystemExit(str(exc))
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__)
        return
    if "--offline-check" in sys.argv:
        overrides={}
        for arg in sys.argv[1:]:
            if arg=="--offline-check":continue
            if not arg.startswith("_") or ":=" not in arg:
                raise SystemExit("离线参数格式：_参数名:=值，例如 _inject_disturbance:=false")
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
    node = HermitePathGuidance(rospy, PoseStamped, Odometry, Twist, Float64, String)
    node.run()


if __name__ == "__main__":
    main()


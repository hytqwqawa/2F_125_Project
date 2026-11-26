#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单文件 ROS 1 小车任务交接实验，基于已经离线验证的紧凑场景。

运行方法：
    python3 handover.py --check        # 不连接 ROS，仅检查默认任务的合成
    rosrun my_ackermann handover.py      # 实物运行，保持原有 ROS 话题

摆放与计时：
    将动捕 marker 放在约 (-2.17, -1.64) m，车头朝向 40 deg。
    marker 穿过 (-2.0, -1.5) m 处、法向为 40 deg 的起始平面时开始计时。
    原任务曲率 +0.25 1/m。计时约 2 s 时申请新任务。
    绝对截止时刻为起始平面计时后的 14 s，并非交接后再运行 14 s。
    新任务目标 marker 为 (2.6, 1.25) m，终端朝向 5 deg。

只需要本文件，不读取其他本地 py、JSON 配置或轨迹文件。
依赖为 ROS 1 的 rospy、tf 和消息包，以及 NumPy。
所有可调场景参数集中在下方 DEFAULT_CONFIG，也可用 ROS 私有参数覆盖。
模型速度为 0.400 m/s，0.414 只作为沿用的底盘速度指令标定值。

控制顺序：起始平面对准 -> 原曲率任务 -> 准入与预算匹配 ->
实际状态反馈 -> 有状态门限的终端 PNG -> 近点退出并锁定航向保持 -> 停车。
准入失败时保留原任务，并在原任务超时后停车。
终端 PNG 是实物数值处理，不能直接继承理想模型的精确定时定姿态证明。
原始几何前置角、未限幅曲率和限幅后指令均单独记录。

v3 只调整实物末段：PNG 接入航向门限保持本次成功实验的 2.5 deg。
距离不超过 0.16 m 且航向、横向及预计过线误差满足门限时，提前退出 PNG。
正常退出以 0.08 s 平滑转为航向保持，不再重新进入 PNG。
0.05 m 近点保护、越过虚拟终点平面或到达截止时刻也会退出 PNG。
航向保持只用实际航向与新鲜的里程计角速度，不再使用 LOS/R。
场景、预算匹配、车速标定、主反馈段和底层角速度伺服保持原实现。

默认日志目录为 ~/phase_field_logs，可用 _log_dir:=/absolute/path 覆盖。
每次生成同一前缀的 CSV、_events.jsonl、_summary.json，以及准入成功后
生成的 _profile.json。它们是实验输出，不是运行所需的输入文件。
"""
import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from datetime import datetime

import numpy as np


# 场景、任务和接口参数。通常只需修改这一处。
DEFAULT_CONFIG = {
    'speed_ref_mps': 0.4,
    'speed_cmd_feedforward_mps': 0.414,
    'kinematic_offset_m': 0.065,
    'start_marker_x_m': -2.0,
    'start_marker_y_m': -1.5,
    'start_heading_deg': 40.0,
    'incoming_curvature_1pm': 0.25,
    'auto_task': True,
    'auto_task_time_s': 2.0,
    'target_marker_x_m': 2.6,
    'target_marker_y_m': 1.25,
    'target_heading_deg': 5.0,
    'absolute_deadline_from_start_s': 14.0,
    'fov_limit_deg': 55.0,
    'curvature_reference_1pm': 0.5,
    'bernstein_degree': 11,
    'terminal_order_kf': 2.35,
    'subinterval_count': 8,
    'phase_grid_points': 6001,
    'lut_points': 2400,
    'k_sigma': 0.5,
    'sigma_power': 0.5,
    'rho_chi_high': 0.03,
    'rho_chi_low': 0.02,
    'terminal_range_switch_m': 1.2,
    'terminal_phase_switch_deg': 0.5,
    'terminal_heading_error_limit_deg': 2.5,
    'terminal_cross_track_limit_m': 0.005,
    'terminal_budget_gap_limit_m': 0.02,
    'terminal_png_gain': 3.0,
    'terminal_png_blend_time_s': 0.2,
    'terminal_png_range_floor_m': 0.03,
    'terminal_png_exit_range_m': 0.16,
    'terminal_png_exit_heading_error_deg': 1.0,
    'terminal_png_exit_cross_track_m': 0.005,
    'terminal_png_exit_predicted_crossing_error_m': 0.005,
    'terminal_png_guard_range_m': 0.05,
    'terminal_hold_blend_time_s': 0.08,
    'terminal_hold_heading_gain': 1.5,
    'terminal_hold_yaw_damping': 0.25,
    'coast_after_deadline_s': 0.5,
    'late_crossing_timeout_s': 0.7,
    'old_task_timeout_s': 6.0,
    'pose_watchdog_s': 0.1,
    'maximum_synthesis_pose_age_s': 0.08,
    'start_cross_track_abort_m': 0.025,
    'start_heading_abort_deg': 2.0,
    'maximum_marker_abs_x_m': 3.2,
    'maximum_marker_abs_y_m': 1.75,
    'require_nominal_xy_increasing': True,
    'pose_topic': '/vrpn_client_node/car1/pose',
    'odom_topic': '/car1/odom',
    'cmd_topic': '/car1/cmd_vel',
    'new_task_topic': '/phase_field_handover/new_task',
    'status_topic': '/phase_field_handover/status',
}

# 保留原有 CSV 前 64 列，后接任务交接和 PNG 诊断列。
LEGACY_CSV_COLUMNS = ['ros_time', 'pose_stamp', 'pose_age', 'pose_dt', 'fresh_pose', 'pose_seq', 'pose_stamp_source', 'state', 't_guidance', 'x_marker', 'y_marker', 'yaw_deg', 'x_kin', 'y_kin', 'kin_offset_m', 'speed_odom', 'speed_ref', 'speed_cmd', 'R', 'los_deg', 'sigma_deg', 'z_deg', 'S_cmd', 'chi_used', 'chi_direct', 'chi_hat', 'chi_hat_minus_direct', 'rho_chi', 'reg_mu', 'control_mode', 'kappa', 'gamma', 'q_c', 'qd', 'dqdz', 'h_budget_deg', 'e_budget_deg', 'u_budget', 'h_profile_deg', 'e_profile_deg', 'u_profile', 'h_deg', 'e_sigma_deg', 'u_raw', 'u_cmd', 'omega_raw', 'omega_cmd', 'omega_des', 'omega_servo_pre', 'omega_odom', 'omega_odom_filt', 'yaw_rate_error', 'u_actual_est', 'odom_age', 'yaw_servo_active', 'yaw_servo_saturated', 'omega_integral_term', 'yaw_integrator_active', 'fov_margin_deg', 'curvature_margin', 'paper_fov_violation', 'paper_u_violation', 'hard_saturation_active', 'terminal_hold_active']


def load_ros():
    """Only the hardware entry point imports ROS; --check needs NumPy only."""
    global rospy, tf, PoseStamped, Twist, Odometry, Float64, String
    import rospy
    import tf
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Float64, String


# ---------- Bernstein 细分、准入和单参数预算匹配 ----------


def wrap(angle):
    return (float(angle)+math.pi)%(2*math.pi)-math.pi

class AdmissionError(ValueError):
    def __init__(self, reason, details=None):
        ValueError.__init__(self, reason)
        self.details = dict(details or {})
        self.details['reason'] = reason

def basis(n, x):
    x=np.asarray(x)
    return np.array([math.comb(n,i)*x**i*(1-x)**(n-i) for i in range(n+1)])

class HandoverSolution:
    def __init__(self, values):
        self.__dict__.update(values)

    def phase_profile(self,z):
        if z<=0:return 0.0,self.a_f
        x=min(float(z)/self.z0,1.0)
        q=float(np.dot(self.coefficients,basis(self.n,x)))
        qp=float(self.n*np.dot(np.diff(self.coefficients),basis(self.n-1,x))/self.z0)
        return q,qp

    def gain(self,z):
        """Value and log derivative from ONE Hermite interpolant."""
        z=float(z)
        if z<=0:return self.k_f,0.0
        if z<self.lut['z'][0]:
            slope=(self.lut['kappa'][0]-self.k_f)/self.lut['z'][0]
            kappa=self.k_f+slope*z
            return kappa,slope/kappa
        z=min(z,self.z0);x=math.log(z);xx=self._log_z
        i=min(max(int(np.searchsorted(xx,x))-1,0),len(xx)-2)
        width=xx[i+1]-xx[i];t=(x-xx[i])/width
        y0,y1=self._log_kappa[i:i+2];d0,d1=self._log_kappa_slopes[i:i+2]
        h00=2*t**3-3*t*t+1;h10=t**3-2*t*t+t
        h01=-2*t**3+3*t*t;h11=t**3-t*t
        value=h00*y0+h10*width*d0+h01*y1+h11*width*d1
        derivative=((6*t*t-6*t)*y0+(3*t*t-4*t+1)*width*d0+
                    (-6*t*t+6*t)*y1+(3*t*t-2*t)*width*d1)/width
        return math.exp(value),derivative/z

    def metadata(self):
        return dict(n=self.n,K=self.K,k_f=self.k_f,a_f=self.a_f,a=self.a,b=self.b,
                    coefficients=self.coefficients.tolist(),R0=self.R0,z0=self.z0,q0=self.q0,
                    s_branch=self.s_branch,horizon_s=self.horizon_s,
                    incoming_curvature_ref_1pm=self.u_in,T_minus_s=self.T_minus,T_plus_s=self.T_plus,
                    budget_residual_m=self.budget_error,root_iterations=self.iterations,
                    peak_nominal_curvature_1pm=self.peak_u,peak_nominal_look_deg=math.degrees(self.peak_sigma),
                    maximum_local_coefficient=self.max_local,half_angle_FOV_bound=self.qF,
                    initial_profile_curvature_1pm=self.initial_u,
                    synthesis_math_ms=self.math_ms,phase_grid_points=self.grid_points,
                    marker_start_m=list(self.marker_start),marker_target_m=list(self.marker_target),
                    heading_start_deg=math.degrees(self.yaw0),heading_target_deg=math.degrees(self.thetaf),
                    kinematic_start_m=list(self.kin_start),kinematic_target_m=list(self.kin_target),
                    nominal_xy_increasing=self.nominal_xy_increasing,
                    nominal_heading_min_deg=math.degrees(self.heading_min),
                    nominal_heading_max_deg=math.degrees(self.heading_max),
                    peak_check_kind='Numerical phase-grid check; not a global actuator certificate')

class BernsteinHandover:
    def __init__(self,V=.4,n=11,k_f=2.35,K=8,sigma_F_deg=55.,
                 d_eff=.065,grid_points=6001,lut_points=2400,
                 lut_z_min_deg=.02,budget_tolerance_m=1e-12):
        self.V=float(V);self.n=int(n);self.k_f=float(k_f);self.K=int(K)
        self.qF=math.tan(math.radians(sigma_F_deg)/2);self.sigmaF=math.radians(sigma_F_deg)
        self.d_eff=float(d_eff);self.N=int(grid_points);self.lut_points=int(lut_points)
        self.lut_min=math.radians(lut_z_min_deg);self.budget_tolerance=float(budget_tolerance_m)
        if not(self.V>0 and self.n>=4 and self.K>=1 and 2<self.k_f<3 and 0<self.qF<1):
            raise ValueError('Invalid speed, degree, partition, terminal order, or FOV.')
        if self.N<101 or self.N%2!=1 or self.lut_points<32:raise ValueError('Invalid phase grid.')
        self.mu=self.k_f-2;self.a_f=1/(2*self.mu)
        self.lx=np.linspace(0,math.log(1e-24),self.N);self.x=np.exp(self.lx)
        self.B=basis(self.n,self.x);self.Bm=basis(self.n-1,self.x)
        self.lift=np.r_[0.,0.,np.ones(self.n-2),0.]
        self.shape=np.r_[0.,0.,np.linspace(-1,1,self.n-2),0.]
        self.lift_q=self.lift@self.B;self.shape_q=self.shape@self.B
        self.lift_qx=self.n*np.diff(self.lift)@self.Bm
        self.shape_qx=self.n*np.diff(self.shape)@self.Bm
        blocks=[]
        for j in range(1,self.K+1):
            hi=j/self.K;eta=(j-1)/j;L=np.zeros((self.n+1,self.n+1));R=L.copy()
            for i in range(self.n+1):
                for m in range(i+1):L[i,m]=math.comb(i,m)*hi**m*(1-hi)**(i-m)
                for m in range(i,self.n+1):R[i,m]=math.comb(self.n-i,m-i)*eta**(m-i)*(1-eta)**(self.n-m)
            blocks.append(R@L)
        self.D=np.vstack(blocks);self.ell=self.D@self.lift;self.omega=self.D@self.shape
        if np.min(self.D)<0 or np.max(np.abs(self.D.sum(axis=1)-1))>1e-12:
            raise RuntimeError('Invalid subdivision map.')

    def solve(self,marker_start,yaw0,marker_target,thetaf,u_in,horizon_s,
              curvature_reference=.5,require_increasing_xy=True):
        tic=time.perf_counter()
        pm=np.asarray(marker_start,dtype=float);pfm=np.asarray(marker_target,dtype=float)
        numbers=list(pm)+list(pfm)+[yaw0,thetaf,u_in,horizon_s]
        if not all(math.isfinite(float(v)) for v in numbers):raise AdmissionError('Nonfinite task data.')
        if pm.shape!=(2,) or pfm.shape!=(2,) or horizon_s<=0:raise AdmissionError('Invalid task dimensions/horizon.')
        p0=pm-self.d_eff*np.array([math.cos(yaw0),math.sin(yaw0)])
        pf=pfm-self.d_eff*np.array([math.cos(thetaf),math.sin(thetaf)])
        R0=float(np.linalg.norm(pf-p0));lam=math.atan2(*(pf-p0)[::-1]);bearing=wrap(lam-thetaf)
        s=1.0 if bearing>0 else -1.0;z0=s*bearing;sigma0=wrap(yaw0-lam)
        q0=math.tan(s*sigma0/2);S=self.V*horizon_s
        if R0<=1e-5 or z0<=self.lut_min:raise AdmissionError('Degenerate initial bearing/range for this family.')
        if not(0<s*sigma0<=self.sigmaF and 0<q0<=self.qF):raise AdmissionError('Initial pose outside the selected positive FOV branch.')
        if S<=R0:raise AdmissionError('Available budget must exceed direct range.')
        if self.a_f*z0/self.n>self.qF:raise AdmissionError('Fixed terminal slope is incompatible with this degree/FOV.')
        fixed=np.r_[0.,self.a_f*z0/self.n,np.full(self.n-1,q0)]
        gamma=z0*(1+q0*q0)/(2*self.n)+s*R0*z0*(1+q0*q0)**2*u_in/(4*self.n*q0)
        alpha=self.D@fixed;delta=self.ell-self.omega;active=delta>1e-13
        constant=alpha+gamma*self.ell
        if q0+gamma<0 or np.any(constant[~active]>self.qF+1e-11):
            raise AdmissionError('Fixed handover coefficient violates its FOV/nonnegative bound.')
        left=float(np.max((constant[active]-self.qF)/delta[active]));right=(q0+gamma)/2
        if left>right+1e-12:raise AdmissionError('Empty certified curvature slice.')
        left=min(left,right)
        fixed_q=fixed@self.B;fixed_qx=self.n*np.diff(fixed)@self.Bm
        z=z0*self.x;step=self.lx[1]-self.lx[0]

        def geometry(b):
            a=gamma-b;q=fixed_q+a*self.lift_q+b*self.shape_q
            if np.any(q<=0):raise AdmissionError('Nonpositive candidate profile.')
            qx=fixed_qx+a*self.lift_qx+b*self.shape_qx
            regular=z0*(1-q*q)/(2*(q/self.x))-self.mu
            inc=np.empty(self.N-1)
            inc[::2]=step*(5*regular[:-2:2]+8*regular[1:-1:2]-regular[2::2])/12
            inc[1::2]=step*(-regular[:-2:2]+8*regular[1:-1:2]+5*regular[2::2])/12
            logR=math.log(R0)+self.mu*self.lx+np.r_[0.,np.cumsum(inc)]
            slope=1+self.mu+regular+self.x*qx/q
            lf=(np.log(z)+logR+np.log(q))[::-1];ds=slope[::-1];h=-step
            mid=(lf[:-1]+lf[1:])/2+h*(ds[:-1]-ds[1:])/8
            inc=h*(np.exp(lf[:-1])+4*np.exp(mid)+np.exp(lf[1:]))/6
            tail=math.exp(logR[-1]+math.log(q[-1])+math.log(z[-1])-math.log(self.k_f))
            chi=(tail+np.r_[0.,np.cumsum(inc)])[::-1]
            return q,qx,np.exp(logR),chi

        def budget(b):return R0+geometry(b)[-1][0]
        Tmin=budget(right)/self.V;Tmax=budget(left)/self.V
        details=dict(T_minus_s=float(Tmin),T_plus_s=float(Tmax),requested_horizon_s=float(horizon_s))
        tolerance=max(self.budget_tolerance,16*np.finfo(float).eps*max(S,1.))
        if S<self.V*Tmin-tolerance or S>self.V*Tmax+tolerance:
            raise AdmissionError('Deadline outside the certified handover interval.',details)
        best_b=None;residual=float('inf');iterations=0
        for b in [left,right]:
            r=budget(b)-S
            if abs(r)<abs(residual):best_b=b;residual=r
        if abs(residual)>tolerance:
            for iterations in range(1,71):
                mid=(left+right)/2;r=budget(mid)-S
                if abs(r)<abs(residual):best_b=mid;residual=r
                if abs(r)<=tolerance or mid==left or mid==right:break
                if r>0:left=mid
                else:right=mid
        if abs(residual)>tolerance:raise AdmissionError('Scalar budget matching did not converge.',details)
        b=best_b;a=gamma-b;c=fixed+a*self.lift+b*self.shape
        q,qx,R,chi=geometry(b)
        u=-2*s*q*(1+q*q+2*qx/z0)/(R*(1+q*q)**2)
        sigma=2*s*np.arctan(q);headings=thetaf+s*z+sigma
        peak=float(np.max(abs(u)));max_local=float(np.max(self.D@c))
        if max_local>self.qF+1e-10 or np.min(c)<-1e-10:raise AdmissionError('Subdivision check failed.',details)
        if peak>curvature_reference+1e-5:
            details.update(nominal_peak_curvature_1pm=peak,curvature_reference_1pm=curvature_reference)
            raise AdmissionError('Numerical nominal curvature demand exceeds the configured reference.',details)
        # Marker velocity includes the calibrated longitudinal shift.
        marker_vx=self.V*(np.cos(headings)-self.d_eff*u*np.sin(headings))
        marker_vy=self.V*(np.sin(headings)+self.d_eff*u*np.cos(headings))
        increasing=bool(np.all(marker_vx>0)&np.all(marker_vy>0))
        if require_increasing_xy and not increasing:raise AdmissionError('Nominal marker x/y are not both increasing.',details)
        lo=min(self.lut_min,z0/10);zl=np.geomspace(lo,z0,self.lut_points)
        ql=c@basis(self.n,zl/z0)
        qpl=self.n*np.diff(c)@basis(self.n-1,zl/z0)/z0
        Rl=np.exp(np.interp(np.log(zl),np.log(z[::-1]),np.log(R[::-1])))
        cl=np.exp(np.interp(np.log(zl),np.log(z[::-1]),np.log(chi[::-1])))
        kappa=zl*Rl*ql/cl
        g=1/zl+(1-ql*ql)/(2*ql)+qpl/ql-Rl*ql/cl
        initial_u=float(u[0])
        if abs(initial_u-u_in)>1e-9:raise RuntimeError('Initial curvature identity failed.')
        values=dict(n=self.n,K=self.K,k_f=self.k_f,a_f=self.a_f,a=float(a),b=float(b),
            coefficients=c,R0=R0,z0=z0,q0=q0,qF=self.qF,s_branch=s,horizon_s=float(horizon_s),
            u_in=float(u_in),T_minus=float(Tmin),T_plus=float(Tmax),budget_error=float(residual),
            iterations=iterations,peak_u=peak,peak_sigma=float(np.max(abs(sigma))),initial_u=initial_u,
            max_local=max_local,math_ms=1000*(time.perf_counter()-tic),grid_points=self.N,
            marker_start=pm.tolist(),marker_target=pfm.tolist(),kin_start=p0.tolist(),kin_target=pf.tolist(),
            yaw0=float(yaw0),thetaf=float(thetaf),nominal_xy_increasing=increasing,
            heading_min=float(headings.min()),heading_max=float(headings.max()),
            lut=dict(z=zl,kappa=kappa,gamma=g,qd=ql,dqdz=qpl,Rd=Rl,chi_d=cl),
            _log_z=np.log(zl),_log_kappa=np.log(kappa),_log_kappa_slopes=zl*g)
        return HandoverSolution(values)

def clean_json(value):
    if isinstance(value,dict):return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean_json(v) for v in value]
    if hasattr(value,'item'):return clean_json(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

# ---------- 原接口回调、在线反馈、终端切换和日志 ----------

class MotionBudgetHandover:
    STATE_APPROACH = 0
    STATE_GUIDANCE = 1
    STATE_TERMINAL_HOLD = 2
    STATE_POST_T = 3
    STATE_DONE = 4
    STATE_ABORT = 5
    STATE_OLD_TASK=6
    STATE_TERMINAL_PNG=7
    VERSION='PNG-compact-v3-heading-hold'
    EXTRA_COLUMNS=[
        't_experiment','task_id','task_receive_ros_time','task_receive_elapsed_s',
        'activation_pose_stamp','activation_publish_ros_time','activation_elapsed_s',
        'absolute_deadline_ros_time','deadline_elapsed_s','remaining_horizon_s',
        'incoming_curvature_ref_1pm','admission_pass','admission_Tminus_s','admission_Tplus_s',
        'profile_a','profile_b','synthesis_time_ms','synthesis_pose_age_s',
        'initial_angle_error_deg','initial_curvature_jump_raw_1pm',
        'initial_actuator_command_jump_radps','target_marker_x_m','target_marker_y_m',
        'target_heading_deg','gate_crossing_reported','deadline_metrics_reported',
        'sigma_law','abort_reason',
        'controller_version','terminal_guidance_type','png_active','png_N',
        'png_elapsed_s','png_blend_mu','u_png_raw','png_range_used_m',
        'png_range_regularized','terminal_heading_error_deg',
        'terminal_cross_track_m','terminal_budget_gap_m',
        'png_exit_latched','png_exit_reason','heading_hold_elapsed_s',
        'heading_hold_blend_mu','u_heading_hold_target',
        'heading_hold_rate_feedback_radps','predicted_crossing_error_m']

    def __init__(self):
        rospy.init_node('motion_budget_phase_field_handover_png',anonymous=True)
        self.cfg={k:rospy.get_param('~'+k,v) for k,v in DEFAULT_CONFIG.items()}
        c=self.cfg
        self.V=float(c['speed_ref_mps']);self.V_cmd_ff=float(c['speed_cmd_feedforward_mps'])
        self.d_eff=float(c['kinematic_offset_m'])
        self.start_x=float(c['start_marker_x_m']);self.start_y=float(c['start_marker_y_m'])
        self.theta_0_nom=math.radians(c['start_heading_deg'])
        self.old_u=float(c['incoming_curvature_1pm'])
        self.target_x=float(c['target_marker_x_m']);self.target_y=float(c['target_marker_y_m'])
        self.theta_f=math.radians(c['target_heading_deg'])
        self.target_kin_x=self.target_x-self.d_eff*math.cos(self.theta_f)
        self.target_kin_y=self.target_y-self.d_eff*math.sin(self.theta_f)
        self.sigma_F=math.radians(c['fov_limit_deg']);self.u_max_paper=float(c['curvature_reference_1pm'])
        self.u_hard=self.u_max_paper;self.omega_hard=self.V*self.u_hard
        self.k_sigma=float(c['k_sigma']);self.sigma_power=float(c['sigma_power'])
        self.sigma_law='finite_time'
        self.rho_chi_high=float(c['rho_chi_high']);self.rho_chi_low=float(c['rho_chi_low'])
        self.terminal_R_switch=float(c['terminal_range_switch_m'])
        self.terminal_z_switch=math.radians(c['terminal_phase_switch_deg'])
        self.terminal_heading_limit=math.radians(c['terminal_heading_error_limit_deg'])
        self.terminal_cross_track_limit=float(c['terminal_cross_track_limit_m'])
        self.terminal_budget_gap_limit=float(c['terminal_budget_gap_limit_m'])
        self.png_N=float(c['terminal_png_gain'])
        self.png_blend_time=float(c['terminal_png_blend_time_s'])
        self.png_range_floor=float(c['terminal_png_range_floor_m'])
        self.png_exit_range=float(c['terminal_png_exit_range_m'])
        self.png_exit_heading_limit=math.radians(c['terminal_png_exit_heading_error_deg'])
        self.png_exit_cross_track_limit=float(c['terminal_png_exit_cross_track_m'])
        self.png_exit_projected_limit=float(c['terminal_png_exit_predicted_crossing_error_m'])
        self.png_guard_range=float(c['terminal_png_guard_range_m'])
        self.hold_blend_time=float(c['terminal_hold_blend_time_s'])
        self.terminal_heading_gain=float(c['terminal_hold_heading_gain'])
        self.hold_yaw_damping=float(c['terminal_hold_yaw_damping'])
        self.heading_hold_start_sec=None;self.heading_hold_entry=None
        self.heading_hold_entry_u=0.;self.heading_hold_actual_blend_time=0.
        self.png_exit_reason=''
        self.png_start_sec=None;self.png_end_sec=None;self.png_entry_u=0.
        self.png_entry=None;self.png_sample_count=0;self.png_saturation_count=0
        self.png_regularized_count=0;self.png_min_range=float('inf')
        self.png_peak_raw_curvature=0.;self.png_peak_sigma=0.
        self.raw_predeadline_peak_sigma=0.;self.phase_field_peak_sigma=0.
        self.first_pre_crossing_fov_violation=None;self.pre_crossing_fov_violation_samples=0
        self.pose_watchdog_s=float(c['pose_watchdog_s'])
        self.approach_line_gain=.8;self.approach_heading_gain=1.2
        self.approach_omega_max=self.omega_hard
        self.start_y_abort=float(c['start_cross_track_abort_m'])
        self.start_yaw_abort=math.radians(c['start_heading_abort_deg'])
        self.start_speed_warn=.36
        self.n_bern=int(c['bernstein_degree']);self.k_f=float(c['terminal_order_kf'])
        self.a_f=1/(2*(self.k_f-2));self.lut_z_min=math.radians(.02)
        self.lut_N=int(c['lut_points']);self.solution=None;self.lut=None
        self.s_branch=1.;self.z0_nom=1.;self.a_star=float('nan');self.b_star=float('nan')
        self.T=0.;self.S0=0.;self.R0_nom=float('nan');self.q0=float('nan')
        self.qF=math.tan(self.sigma_F/2)

        # These values retain the supplied V15 low-level implementation.
        self.k_omega=.12;self.k_i_omega=.20;self.omega_i_max=.018
        self.omega_i_leak_tau=.50;self.yaw_rate_filter_tau=.025;self.odom_watchdog_s=.15
        self.omega_actuator_max=.24;self.omega_slew_limit=2.0
        self.omega_i=0.;self.yaw_integrator_clamp_count=0;self.yaw_integrator_active_count=0
        self.peak_abs_omega_i=0.;self.last_v_cmd=0.;self.last_omega_cmd=0.
        self.profile_mode_latched=False;self.regularization_start_time=None;self.profile_latch_time=None
        self.terminal_switch_time=None
        self.pose_lock=threading.Lock();self.task_lock=threading.Lock()
        self.current_x=0.;self.current_y=0.;self.current_yaw=0.;self.pose_received=False
        self.pose_seq=0;self.last_pose_stamp=None;self.last_pose_rx_time=None;self.pose_stamp_source='none'
        self.actual_speed=0.;self.actual_yaw_rate=0.;self.yaw_rate_filt=0.
        self.yaw_rate_filter_initialized=False;self.last_odom_rx_time=None;self.odom_received=False
        self.last_processed_pose_seq=-1;self.last_processed_pose_stamp=None;self.prev_processed_pose=None
        self.last_control_vals={};self.last_control_t=-1.;self.last_guidance_elapsed=None;self.chi_hat=None
        self.experiment_start_time=None;self.guidance_start_time=None;self.deadline_sec=None
        self.state=self.STATE_APPROACH;self.abort_reason='';self._last_loop_sec=None
        self._pending_task=None;self._callback_events=[];self._auto_sent=False
        self.current_task_id='';self.task_receive_sec=None;self.activation_publish_sec=None
        self.activation_pose_sec=None;self._synthesis_ms=float('nan');self._synthesis_age=float('nan')
        self._admission_pass=-1;self._Tminus=float('nan');self._Tplus=float('nan')
        self._incoming_u=self.old_u;self._initial_angle_error=float('nan')
        self._initial_u_jump=float('nan');self._initial_actuator_jump=float('nan')
        self._handover_before_cmd=0.;self._first_guidance_command=True
        self._log_pose=None;self._metric_prev=None;self._request_count=0
        self.crossing_reported=False;self.deadline_metrics=None;self.crossing_metrics=None
        self._closed=False;self._last_outer_u=0.;self._current_pose_dt=float('nan')
        self.full_peak_outer_curvature=0.
        for key in ['peak_abs_sigma','peak_abs_u_raw','peak_abs_u_cmd','peak_abs_u_actual_est',
                    'peak_abs_omega_actuator','hard_sat_time','max_abs_chi_gap','max_pose_age','max_pose_dt']:
            setattr(self,key,0.)
        for key in ['yaw_servo_sat_count','guidance_control_samples','hard_sat_sample_count','stale_loop_count']:
            setattr(self,key,0)
        self.min_chi_direct=float('inf')
        self._validate_config()
        self.synth=BernsteinHandover(self.V,self.n_bern,self.k_f,int(c['subinterval_count']),
            c['fov_limit_deg'],self.d_eff,int(c['phase_grid_points']),self.lut_N)
        # Fixed basis/subdivision maps are prepared before the car moves.
        log_dir=os.path.expanduser(rospy.get_param('~log_dir','~/phase_field_logs'))
        os.makedirs(log_dir,exist_ok=True)
        stem='phase_field_handover_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.log_stem=os.path.join(log_dir,stem);self.csv_path=self.log_stem+'.csv'
        self.csv_file=open(self.csv_path,'w',newline='');plain_writer=csv.writer(self.csv_file)
        plain_writer.writerow(LEGACY_CSV_COLUMNS+self.EXTRA_COLUMNS)
        self.csv_writer=plain_writer;self.csv_rows_since_flush=0
        self.event_file=open(self.log_stem+'_events.jsonl','w')
        self.cmd_pub=rospy.Publisher(c['cmd_topic'],Twist,queue_size=10)
        self.status_pub=rospy.Publisher(c['status_topic'],String,queue_size=10,latch=True)
        # Existing scalar telemetry names are retained for old monitoring tools.
        names=['R','sigma_deg','z_deg','chi_used','chi_hat','chi_direct','chi_gap','rho_chi','reg_mu',
               'q_c','qd','h_deg','e_sigma_deg','u_budget','u_profile','u_raw','u_cmd','omega_cmd','omega_des',
               'omega_servo_pre','omega_odom','omega_odom_filt','yaw_rate_error','omega_integral_term',
               'u_actual_est','speed_odom','speed_ref','speed_cmd','u_png_raw','png_blend_mu']
        self.pubs={n:rospy.Publisher('/phase_field_a1/'+n,Float64,queue_size=10) for n in names}
        rospy.Subscriber(c['pose_topic'],PoseStamped,self.pose_callback,queue_size=1)
        rospy.Subscriber(c['odom_topic'],Odometry,self.odom_callback,queue_size=1)
        rospy.Subscriber(c['new_task_topic'],String,self.task_callback,queue_size=1)
        rospy.on_shutdown(self.shutdown_hook);self.rate=rospy.Rate(50)
        self.event('INITIALIZED',configuration=c,source_interface='exp1.py V15',controller_version=self.VERSION,
                   note='V_ref=0.4 is the model speed; 0.414 is actuator feedforward only.')
        staging_x=self.start_x-.22*math.cos(self.theta_0_nom)
        staging_y=self.start_y-.22*math.sin(self.theta_0_nom)
        rospy.loginfo('%s: place marker near (%.3f, %.3f) m, yaw %.1f deg.',
                      self.VERSION,staging_x,staging_y,math.degrees(self.theta_0_nom))
        rospy.loginfo('Start plane through (%.2f,%.2f), normal %.1f deg; V_ref %.3f / V_cmd %.3f.',
                      self.start_x,self.start_y,math.degrees(self.theta_0_nom),self.V,self.V_cmd_ff)
        rospy.loginfo('Old curvature %.3f 1/m; auto task=%s at %.2f s; default deadline %.2f s.',
                      self.old_u,str(c['auto_task']),c['auto_task_time_s'],c['absolute_deadline_from_start_s'])
        rospy.loginfo('Runtime ROS topics unchanged: %s, %s, %s',c['pose_topic'],c['odom_topic'],c['cmd_topic'])
        rospy.loginfo('New task goal: marker (%.2f, %.2f) m, heading %.1f deg.',
                      self.target_x,self.target_y,math.degrees(self.theta_f))
        rospy.loginfo('New task topic: %s [std_msgs/String JSON].',c['new_task_topic'])
        rospy.loginfo('CSV: %s',self.csv_path)
        rospy.loginfo('Events: %s_events.jsonl',self.log_stem)
        rospy.loginfo('Summary: %s_summary.json',self.log_stem)
        rospy.loginfo('Profile (after admission): %s_profile.json',self.log_stem)
        rospy.loginfo('%s: terminal PNG N=%.1f, entry range %.2f m, blend %.2f s, denominator floor %.3f m.',
                      self.VERSION,self.png_N,self.terminal_R_switch,self.png_blend_time,self.png_range_floor)
        rospy.loginfo('PNG exit: R<=%.2f m, heading error<=%.1f deg, cross track<=%.1f mm; guard %.2f m.',
                      self.png_exit_range,math.degrees(self.png_exit_heading_limit),
                      1000*self.png_exit_cross_track_limit,self.png_guard_range)
        rospy.loginfo('Heading hold: blend %.2f s, gain %.2f /s, yaw damping %.2f; PNG will not re-enter.',
                      self.hold_blend_time,self.terminal_heading_gain,self.hold_yaw_damping)

    def _validate_config(self):
        c=self.cfg
        if not(0<self.V<=.5 and 0<self.V_cmd_ff<=.5 and self.d_eff>=0):raise ValueError('Invalid speed or marker offset.')
        if abs(self.old_u)>self.u_hard:raise ValueError('Incoming curvature exceeds configured authority.')
        if self.k_sigma<=0 or not(0<self.sigma_power<1):raise ValueError('Invalid transverse-law gains.')
        if not(0<self.rho_chi_low<self.rho_chi_high):raise ValueError('Invalid terminal blending thresholds.')
        if not(0<c['maximum_synthesis_pose_age_s']<=self.pose_watchdog_s):raise ValueError('Invalid synthesis timestamp tolerance.')
        if c['auto_task'] and c['absolute_deadline_from_start_s']<=c['auto_task_time_s']:
            raise ValueError('Deadline must follow the task receipt time.')
        if not(isinstance(c['auto_task'],bool) and isinstance(c['require_nominal_xy_increasing'],bool)):
            raise ValueError('Boolean settings must be JSON/ROS booleans.')
        if not(math.isfinite(self.png_N) and 2<self.png_N<=6):raise ValueError('PNG gain must be finite and in (2,6].')
        if not(0<self.png_range_floor<self.terminal_R_switch and 0<=self.png_blend_time<=1):
            raise ValueError('Invalid PNG range floor or transition time.')
        if not(0<self.terminal_heading_limit<math.pi/2 and self.terminal_cross_track_limit>0 and self.terminal_budget_gap_limit>0):
            raise ValueError('Invalid terminal admission tolerances.')
        values=[self.png_exit_range,self.png_exit_heading_limit,self.png_exit_cross_track_limit,
                self.png_exit_projected_limit,self.png_guard_range,self.hold_blend_time,
                self.terminal_heading_gain,self.hold_yaw_damping]
        if not all(math.isfinite(x) for x in values):raise ValueError('Nonfinite terminal hold setting.')
        if not(self.png_range_floor<self.png_guard_range<self.png_exit_range<self.terminal_R_switch):
            raise ValueError('Require PNG floor < guard range < exit range < entry range.')
        if not(0<self.png_exit_heading_limit<math.pi/4 and self.png_exit_cross_track_limit>0 and self.png_exit_projected_limit>0):
            raise ValueError('Invalid PNG exit pose tolerances.')
        if not(0<=self.hold_blend_time<=.3 and 0<self.terminal_heading_gain<=5 and 0<=self.hold_yaw_damping<=1):
            raise ValueError('Invalid heading hold gains or transition time.')

    def transverse(self,error):
        return -self.k_sigma*math.copysign(abs(error)**self.sigma_power,error) if error else 0.

    def lookup_gain(self,z):return self.solution.gain(z)

    def lookup_phase_profile(self,z):return self.solution.phase_profile(z)

    def feedback_control(self,R,z,chi,sigma):
        if min(R,z,chi)<=0:raise ValueError('Budget feedback requires positive R,z,chi.')
        kappa,gamma=self.lookup_gain(z);q=kappa*chi/(R*z)
        if not(math.isfinite(q) and q>0):raise ValueError('Invalid half-angle command.')
        h=2*self.s_branch*math.atan(q);e=self.normalize_angle(sigma-h)
        factor=2*self.s_branch*q/(1+q*q)
        F0=-math.cos(sigma);F1=-self.s_branch*math.sin(sigma)/R
        F2=-2*math.sin(sigma/2)**2
        DhF=factor*(-F0/R+(gamma-1/z)*F1+F2/chi)
        u=DhF-math.sin(sigma)/R+self.transverse(e);limited=self.sat(u,-self.u_hard,self.u_hard)
        return dict(kappa=kappa,gamma=gamma,q_c=q,h=h,e_sigma=e,u_raw=u,u_cmd=limited,hard_sat=abs(u-limited)>1e-10)

    def terminal_profile_control(self,R,z,sigma):
        if R<=0 or z<=0:raise ValueError('Profile feedback requires positive R,z.')
        q,qp=self.lookup_phase_profile(z);h=2*self.s_branch*math.atan(q);e=self.normalize_angle(sigma-h)
        u=-2*qp*math.sin(sigma)/(R*(1+q*q))-math.sin(sigma)/R+self.transverse(e)
        return dict(qd=q,dqdz=qp,h_profile=h,e_profile=e,u_profile=u)

    def terminal_errors(self,pose,vals):
        """Gate errors of the SAME virtual kinematic point used by guidance."""
        R=vals['R'];z=vals['z']
        parallel=R*math.cos(z)
        return dict(terminal_heading_error_deg=math.degrees(self.normalize_angle(pose['yaw']-self.theta_f)),
                    terminal_cross_track_m=-self.s_branch*R*math.sin(z),
                    terminal_budget_gap_m=vals['S_cmd']-parallel,d_parallel=parallel)

    def terminal_ready(self,vals,remaining):
        return (self.profile_mode_latched and remaining>0
                and 0<vals['R']<=self.terminal_R_switch and vals['d_parallel']>0
                and abs(vals['z'])<=self.terminal_z_switch
                and abs(vals['terminal_heading_error_deg'])<=math.degrees(self.terminal_heading_limit)
                and abs(vals['terminal_cross_track_m'])<=self.terminal_cross_track_limit
                and abs(vals['terminal_budget_gap_m'])<=self.terminal_budget_gap_limit)

    def begin_png(self,pose,vals,t):
        self.state=self.STATE_TERMINAL_PNG;self.terminal_switch_time=t
        self.png_start_sec=pose['stamp'].to_sec();self.png_entry_u=self._last_outer_u
        self.png_entry=dict(t_experiment_s=self.png_start_sec-self.experiment_start_time.to_sec(),
            guidance_elapsed_s=t,R_m=vals['R'],z_deg=math.degrees(vals['z']),
            sigma_deg=math.degrees(vals['sigma']),heading_error_deg=vals['terminal_heading_error_deg'],
            cross_track_m=vals['terminal_cross_track_m'],budget_gap_m=vals['terminal_budget_gap_m'],
            previous_outer_reference_1pm=self.png_entry_u,N=self.png_N)
        self.event('TERMINAL_PNG_STARTED',**self.png_entry)
        rospy.loginfo('Terminal PNG: R=%.3f m, heading error=%+.3f deg, cross track=%+.4f m.',
                      vals['R'],vals['terminal_heading_error_deg'],vals['terminal_cross_track_m'])

    def terminal_png_control(self,R,sigma,stamp_sec):
        """PNG acts on measured LOS geometry. Limits are applied downstream.

        u=-N*sin(sigma)/R is exact outside the explicitly logged range floor.
        A short smooth transition starts at the previous OUTER reference.
        """
        if not(math.isfinite(R) and R>=0 and math.isfinite(sigma)):
            raise ValueError('Invalid PNG geometry.')
        used=max(R,self.png_range_floor)
        pure=-self.png_N*math.sin(sigma)/used
        elapsed=max(0.,stamp_sec-self.png_start_sec)
        weight=1. if self.png_blend_time==0 else self.sat(elapsed/self.png_blend_time,0.,1.)
        weight=weight*weight*(3-2*weight)
        raw=(1-weight)*self.png_entry_u+weight*pure
        return dict(u_raw=raw,u_png_raw=pure,png_blend_mu=weight,png_range_used_m=used,
                    png_range_regularized=R<self.png_range_floor,png_elapsed_s=elapsed)

    def projected_crossing_error(self,vals):
        """Predicted MARKER cross-track error if the present heading were held.

        The calibrated marker offset is included. This is an admission
        diagnostic for the practical straight tail, not a terminal guarantee.
        """
        psi=math.radians(vals['terminal_heading_error_deg'])
        if abs(psi)>=math.pi/2-.01:return float('nan')
        return vals['terminal_cross_track_m']+(vals['d_parallel']+self.d_eff)*math.tan(psi)

    def png_exit_test(self,vals,remaining):
        """Choose an irreversible exit before point-target geometry is singular."""
        if self.crossing_reported:return 'measured_target_plane_crossing'
        if remaining<=0:return 'fixed_deadline_reached'
        if vals['d_parallel']<=0:return 'virtual_terminal_plane_reached'
        if vals['R']<=self.png_guard_range:return 'near_point_guard'
        projected=self.projected_crossing_error(vals)
        if (vals['R']<=self.png_exit_range
                and abs(vals['terminal_heading_error_deg'])<=math.degrees(self.png_exit_heading_limit)
                and abs(vals['terminal_cross_track_m'])<=self.png_exit_cross_track_limit
                and math.isfinite(projected) and abs(projected)<=self.png_exit_projected_limit):
            return 'pose_ready_for_heading_hold'
        return None

    def begin_heading_hold(self,pose,vals,t,reason):
        """Latch heading hold. Its feedback no longer contains LOS or 1/R."""
        if self.heading_hold_start_sec is not None:return
        stamp=pose['stamp'].to_sec()
        self.heading_hold_start_sec=stamp;self.heading_hold_entry_u=self._last_outer_u
        self.png_exit_reason=reason
        # At a guard/plane/deadline exit, remove near-point PNG immediately.
        self.heading_hold_actual_blend_time=(self.hold_blend_time
            if reason=='pose_ready_for_heading_hold' else 0.)
        self.heading_hold_entry=dict(t_experiment_s=stamp-self.experiment_start_time.to_sec(),
            guidance_elapsed_s=t,reason=reason,R_m=vals['R'],
            heading_error_deg=vals['terminal_heading_error_deg'],
            cross_track_m=vals['terminal_cross_track_m'],
            predicted_marker_crossing_error_m=self.projected_crossing_error(vals),
            remaining_to_marker_plane_m=vals['d_parallel']+self.d_eff*(1-math.cos(
                math.radians(vals['terminal_heading_error_deg']))),
            remaining_time_s=self.deadline_sec-stamp,
            previous_outer_reference_1pm=self.heading_hold_entry_u,
            blend_time_s=self.heading_hold_actual_blend_time)
        if self.png_start_sec is not None and self.png_end_sec is None:
            self.png_end_sec=stamp
            self.event('TERMINAL_PNG_ENDED',reason=reason,duration_s=stamp-self.png_start_sec,R_m=vals['R'])
        self.state=self.STATE_TERMINAL_HOLD
        self.event('TERMINAL_HEADING_HOLD_STARTED',**self.heading_hold_entry)
        rospy.loginfo('PNG EXIT -> heading hold: R=%.3f m, heading error=%+.3f deg, cross track=%+.2f mm, reason=%s.',
                      vals['R'],vals['terminal_heading_error_deg'],1000*vals['terminal_cross_track_m'],reason)

    def heading_hold_control(self,yaw,stamp_sec):
        """Measured heading feedback with mild damping of residual yaw motion."""
        _,omega=self.terminal_heading_controller(yaw)
        u_target=omega/self.V
        elapsed=max(0.,stamp_sec-self.heading_hold_start_sec)
        blend=self.heading_hold_actual_blend_time
        weight=1. if blend<=0 else self.sat(elapsed/blend,0.,1.)
        weight=weight*weight*(3-2*weight)
        u_raw=(1-weight)*self.heading_hold_entry_u+weight*u_target
        return dict(u_raw=u_raw,u_heading_hold_target=u_target,
                    heading_hold_elapsed_s=elapsed,heading_hold_blend_mu=weight,
                    heading_hold_rate_feedback_radps=self.heading_hold_rate_feedback())

    def heading_hold_rate_feedback(self):
        if not(self.odom_received and self.yaw_rate_filter_initialized and self.last_odom_rx_time is not None):return 0.
        age=(rospy.Time.now()-self.last_odom_rx_time).to_sec()
        return self.yaw_rate_filt if 0<=age<=self.odom_watchdog_s else 0.

    def event(self,name,**values):
        payload=clean_json(dict(event=name,ros_time=rospy.Time.now().to_sec(),task_id=self.current_task_id,**values))
        text=json.dumps(payload,ensure_ascii=False,allow_nan=False)
        self.event_file.write(text+'\n');self.event_file.flush()
        self.status_pub.publish(String(data=text))

    def task_callback(self,msg):
        # Callback does not synthesize or write files. The pose loop owns state.
        try:
            data=json.loads(msg.data)
            if not isinstance(data,dict):raise ValueError('Task must be one JSON object.')
            request=self.make_request(data,rospy.Time.now().to_sec())
            with self.task_lock:
                if self._pending_task is not None:raise ValueError('A task is already pending.')
                self._pending_task=request
        except Exception as exc:
            with self.task_lock:self._callback_events.append(('TASK_MESSAGE_REJECTED',str(exc)))

    def make_request(self,data,receive_sec):
        allowed={'task_id','target_x','target_y','theta_f_deg','horizon_s','deadline_ros_sec','deadline_from_start_s'}
        if set(data)-allowed:raise ValueError('Unknown task keys: '+','.join(sorted(set(data)-allowed)))
        required=['target_x','target_y','theta_f_deg']
        if not all(k in data for k in required):raise ValueError('Task needs target_x,target_y,theta_f_deg.')
        times=[k for k in ['horizon_s','deadline_ros_sec','deadline_from_start_s'] if k in data]
        if len(times)!=1:raise ValueError('Provide exactly one of horizon_s,deadline_ros_sec,deadline_from_start_s.')
        values=[float(data[k]) for k in required]+[float(data[times[0]])]
        if not all(math.isfinite(v) for v in values):raise ValueError('Task contains nonfinite numbers.')
        x,y,heading=values[:3]
        if abs(x)>self.cfg['maximum_marker_abs_x_m'] or abs(y)>self.cfg['maximum_marker_abs_y_m']:
            raise ValueError('Target marker is outside the configured working bounds.')
        key=times[0]
        if key=='horizon_s':deadline=receive_sec+values[3]
        elif key=='deadline_ros_sec':deadline=values[3]
        else:
            if self.experiment_start_time is None:raise ValueError('Experiment clock has not started.')
            deadline=self.experiment_start_time.to_sec()+values[3]
        if deadline<=receive_sec:raise ValueError('Task deadline has already expired.')
        task_id=str(data.get('task_id','task_%d'%(self._request_count+1)))[:80]
        return dict(task_id=task_id,target_x=x,target_y=y,thetaf=self.normalize_angle(math.radians(heading)),
                    receive_sec=float(receive_sec),deadline_sec=float(deadline))

    def start_plane_coordinate(self,pose):
        dx=pose['x']-self.start_x;dy=pose['y']-self.start_y
        return math.cos(self.theta_0_nom)*dx+math.sin(self.theta_0_nom)*dy

    def start_line_crossing(self,prev,pose):
        if prev is None:return None
        a=self.start_plane_coordinate(prev);b=self.start_plane_coordinate(pose)
        if not(a<0<=b):return None
        weight=self.sat(-a/(b-a),0.,1.)
        return self.interpolate_pose(prev,pose,weight)

    def interpolate_pose(self,a,b,weight):
        ta=a['stamp'].to_sec();tb=b['stamp'].to_sec()
        return dict(x=a['x']+weight*(b['x']-a['x']),y=a['y']+weight*(b['y']-a['y']),
            yaw=self.normalize_angle(a['yaw']+weight*self.normalize_angle(b['yaw']-a['yaw'])),
            stamp=rospy.Time.from_sec(ta+weight*(tb-ta)))

    def begin_old_task(self,crossing):
        dx=crossing['x']-self.start_x;dy=crossing['y']-self.start_y
        cross=-math.sin(self.theta_0_nom)*dx+math.cos(self.theta_0_nom)*dy
        yaw_error=self.normalize_angle(crossing['yaw']-self.theta_0_nom)
        if abs(cross)>self.start_y_abort or abs(yaw_error)>self.start_yaw_abort:
            self.abort('START_QUALIFICATION_FAILED',cross_track_m=cross,heading_error_deg=math.degrees(yaw_error));return
        self.experiment_start_time=crossing['stamp'];self.state=self.STATE_OLD_TASK
        self.event('OLD_TASK_STARTED',marker_x=crossing['x'],marker_y=crossing['y'],
                   heading_deg=math.degrees(crossing['yaw']),curvature_ref_1pm=self.old_u)

    def try_activate(self,request,pose):
        if self.state!=self.STATE_OLD_TASK:
            self.event('TASK_REJECTED',reason='This experiment permits one handover from OLD_TASK only.');return False
        self._request_count+=1;self.current_task_id=request['task_id']
        self.task_receive_sec=request['receive_sec'];self._admission_pass=0
        horizon=request['deadline_sec']-pose['stamp'].to_sec();tic=time.perf_counter()
        incoming=self._last_outer_u
        # The incoming datum is the SAME outer reference, not the servo output.
        try:
            solution=self.synth.solve([pose['x'],pose['y']],pose['yaw'],
                [request['target_x'],request['target_y']],request['thetaf'],incoming,horizon,
                self.u_max_paper,self.cfg['require_nominal_xy_increasing'])
            now=rospy.Time.now();self._synthesis_ms=1000*(time.perf_counter()-tic)
            self._synthesis_age=max((now-pose['stamp']).to_sec(),self._synthesis_ms/1000.)
            self._Tminus=solution.T_minus;self._Tplus=solution.T_plus
            if self._synthesis_age>self.cfg['maximum_synthesis_pose_age_s']:
                raise AdmissionError('Synthesis pose is too old; old task remains active.',
                                     dict(pose_age_s=self._synthesis_age,T_minus_s=self._Tminus,T_plus_s=self._Tplus))
        except AdmissionError as exc:
            self._synthesis_ms=1000*(time.perf_counter()-tic)
            self._Tminus=exc.details.get('T_minus_s',float('nan'));self._Tplus=exc.details.get('T_plus_s',float('nan'))
            self.event('TASK_REJECTED',**exc.details)
            rospy.logwarn('New task rejected, old task retained: %s',str(exc));return False
        # Activate a result based on THIS fresh measurement and its timestamp.
        # During synthesis the actuator has retained the previous old command.
        self.solution=solution;self.lut=solution.lut;self.s_branch=solution.s_branch
        self.z0_nom=solution.z0;self.R0_nom=solution.R0;self.q0=solution.q0
        self.a_star=solution.a;self.b_star=solution.b;self.T=horizon;self.S0=self.V*horizon
        self.target_x=request['target_x'];self.target_y=request['target_y'];self.theta_f=request['thetaf']
        self.target_kin_x=solution.kin_target[0];self.target_kin_y=solution.kin_target[1]
        self.guidance_start_time=pose['stamp'];self.activation_pose_sec=pose['stamp'].to_sec()
        self.deadline_sec=request['deadline_sec'];self._incoming_u=incoming
        self.chi_hat=self.S0-self.R0_nom;self.last_guidance_elapsed=0.
        self.profile_mode_latched=False;self.regularization_start_time=None;self.profile_latch_time=None
        self.terminal_switch_time=None;self.crossing_reported=False
        self.crossing_metrics=None;self.deadline_metrics=None;self._metric_prev=dict(pose)
        self._handover_before_cmd=self.last_omega_cmd;self._first_guidance_command=True
        self._admission_pass=1;self.state=self.STATE_GUIDANCE
        # In particular, omega_i / odom LPF / actuator command are NOT reset.
        self.event('TASK_ADMITTED',receive_ros_time=self.task_receive_sec,activation_pose_stamp=self.activation_pose_sec,
                   deadline_ros_time=self.deadline_sec,remaining_horizon_s=horizon,
                   synthesis_time_ms=self._synthesis_ms,synthesis_pose_age_s=self._synthesis_age,
                   profile=solution.metadata())
        with open(self.log_stem+'_profile.json','w') as f:
            json.dump(clean_json(dict(profile=solution.metadata(),deadline_ros_time=self.deadline_sec,
                activation_pose_stamp=self.activation_pose_sec,configuration=self.cfg)),f,indent=2,allow_nan=False)
        rospy.loginfo('ADMITTED: T_rem=%.6f s, interval [%.6f, %.6f], a=%.8f b=%.8f, peak=%.4f 1/m.',
            horizon,solution.T_minus,solution.T_plus,solution.a,solution.b,solution.peak_u)
        return True

    def record_terminal_metrics(self,pose):
        previous=self._metric_prev
        if previous is None:self._metric_prev=dict(pose);return
        ta=previous['stamp'].to_sec();tb=pose['stamp'].to_sec()
        if tb<=ta:return
        if self.deadline_metrics is None and ta<=self.deadline_sec<=tb:
            p=self.interpolate_pose(previous,pose,(self.deadline_sec-ta)/(tb-ta))
            self.deadline_metrics=dict(deadline_ros_time=self.deadline_sec,
                position_error_m=math.hypot(p['x']-self.target_x,p['y']-self.target_y),
                heading_error_deg=math.degrees(self.normalize_angle(p['yaw']-self.theta_f)),
                marker_x=p['x'],marker_y=p['y'],heading_deg=math.degrees(p['yaw']),
                interpolation_bracket_s=tb-ta)
            self.event('DEADLINE_EVALUATED',**self.deadline_metrics)
        cf=math.cos(self.theta_f);sf=math.sin(self.theta_f)
        d0=cf*(previous['x']-self.target_x)+sf*(previous['y']-self.target_y)
        d1=cf*(pose['x']-self.target_x)+sf*(pose['y']-self.target_y)
        if not self.crossing_reported and d0<0<=d1:
            p=self.interpolate_pose(previous,pose,-d0/(d1-d0));cross_time=p['stamp'].to_sec()
            self.crossing_reported=True
            self.crossing_metrics=dict(crossing_ros_time=cross_time,timing_error_s=cross_time-self.deadline_sec,
                lateral_error_m=-sf*(p['x']-self.target_x)+cf*(p['y']-self.target_y),
                position_error_m=math.hypot(p['x']-self.target_x,p['y']-self.target_y),
                heading_error_deg=math.degrees(self.normalize_angle(p['yaw']-self.theta_f)))
            self.event('TARGET_PLANE_CROSSED',**self.crossing_metrics)
        self._metric_prev=dict(pose)

    def geometry_values(self,pose):
        R,los,sigma,z=self.geometry_from_pose(pose['x'],pose['y'],pose['yaw'])
        remaining=self.deadline_sec-pose['stamp'].to_sec();S=max(self.V*remaining,0.)
        chi=S-R
        return dict(R=R,los=los,sigma=sigma,z=z,S_cmd=S,chi_used=chi,chi_direct=chi,
                    chi_hat=self.chi_hat,chi_gap=self.chi_hat-chi if self.chi_hat is not None else float('nan'))

    def apply_outer_command(self,u_raw,dt,pose,vals,mode):
        u=self.sat(u_raw,-self.u_hard,self.u_hard)
        servo=self.yaw_rate_servo(self.V_cmd_ff,self.V*u,dt)
        self.full_peak_outer_curvature=max(self.full_peak_outer_curvature,abs(u_raw))
        if self.state==self.STATE_GUIDANCE and self._first_guidance_command:
            self._initial_actuator_jump=servo['omega_cmd']-self._handover_before_cmd
        self._last_outer_u=u
        vals.update(servo);vals.update(speed_ref=self.V,speed_cmd=self.V_cmd_ff,u_raw=u_raw,u_cmd=u,
            omega_raw=self.V*u_raw,control_mode=mode,hard_sat=abs(u-u_raw)>1e-10,
            curvature_margin=self.u_max_paper-abs(u_raw),paper_u_violation=abs(u_raw)>self.u_max_paper)
        if self.guidance_start_time is not None:
            valid_fov=not self.crossing_reported and pose['stamp'].to_sec()<self.deadline_sec
            sigma=vals.get('sigma',float('nan'))
            vals.update(fov_margin_deg=math.degrees(self.sigma_F-abs(sigma)),
                        paper_fov_violation=valid_fov and abs(sigma)>self.sigma_F)
            if valid_fov:self.peak_abs_sigma=max(self.peak_abs_sigma,abs(sigma))
            if pose['stamp'].to_sec()<self.deadline_sec and math.isfinite(sigma):
                self.raw_predeadline_peak_sigma=max(self.raw_predeadline_peak_sigma,abs(sigma))
                if self.state==self.STATE_GUIDANCE:self.phase_field_peak_sigma=max(self.phase_field_peak_sigma,abs(sigma))
            if vals['paper_fov_violation']:
                self.pre_crossing_fov_violation_samples+=1
                if self.first_pre_crossing_fov_violation is None:
                    self.first_pre_crossing_fov_violation=dict(
                        t_experiment_s=pose['stamp'].to_sec()-self.experiment_start_time.to_sec(),
                        R_m=vals['R'],sigma_deg=math.degrees(sigma),control_mode=mode)
                    self.event('FIRST_PRE_CROSSING_FOV_VIOLATION',**self.first_pre_crossing_fov_violation)
            self.peak_abs_u_raw=max(self.peak_abs_u_raw,abs(u_raw));self.peak_abs_u_cmd=max(self.peak_abs_u_cmd,abs(u))
            self.guidance_control_samples+=1
            if vals['hard_sat']:
                self.hard_sat_sample_count+=1;self.hard_sat_time+=dt
        if self.state==self.STATE_TERMINAL_PNG:
            self.png_sample_count+=1;self.png_min_range=min(self.png_min_range,vals['R'])
            self.png_peak_raw_curvature=max(self.png_peak_raw_curvature,abs(vals['u_png_raw']))
            self.png_peak_sigma=max(self.png_peak_sigma,abs(vals['sigma']))
            self.png_saturation_count+=int(vals['hard_sat'])
            self.png_regularized_count+=int(vals['png_range_regularized'])
        self.last_control_vals=dict(vals)
        t=(pose['stamp']-self.guidance_start_time).to_sec() if self.guidance_start_time is not None else -1.
        self.last_control_t=t
        self.write_csv(rospy.Time.now(),pose,mode,t,vals,True,dt)
        telemetry={k:vals[k] for k in self.pubs if k in vals}
        if 'sigma' in vals:telemetry['sigma_deg']=math.degrees(vals['sigma'])
        if 'z' in vals:telemetry['z_deg']=math.degrees(vals['z'])
        if 'h' in vals:telemetry['h_deg']=math.degrees(vals['h'])
        if 'e_sigma' in vals:telemetry['e_sigma_deg']=math.degrees(vals['e_sigma'])
        self.publish_scalar_telemetry(telemetry)

    def step(self):
        now=rospy.Time.now();sec=now.to_sec();pose=self.snapshot_pose()
        dt_loop=.02 if self._last_loop_sec is None else sec-self._last_loop_sec
        self._last_loop_sec=sec
        if not(.001<=dt_loop<=.2):dt_loop=.02
        with self.task_lock:
            events=self._callback_events;self._callback_events=[]
        for name,reason in events:self.event(name,reason=reason)
        if self.state in [self.STATE_DONE,self.STATE_ABORT]:return False
        if pose is None or pose['stamp'] is None:
            self.abort('NO_POSE');return False
        age=(now-pose['stamp']).to_sec()
        if age<-.05 or age>self.pose_watchdog_s:
            self.abort('POSE_WATCHDOG',pose_age_s=age);return False
        if abs(pose['x'])>self.cfg['maximum_marker_abs_x_m'] or abs(pose['y'])>self.cfg['maximum_marker_abs_y_m']:
            self.abort('WORKSPACE_BOUND',marker_x=pose['x'],marker_y=pose['y']);return False
        if pose['seq']==self.last_processed_pose_seq:
            self.republish_last_cmd();self.log_hold_row(now,pose,float('nan'));return True
        stamp=pose['stamp'].to_sec();dt=.02 if self.last_processed_pose_stamp is None else (pose['stamp']-self.last_processed_pose_stamp).to_sec()
        if dt<=0:
            self.abort('NONINCREASING_POSE_TIME',pose_dt_s=dt);return False
        self.last_processed_pose_seq=pose['seq'];self.last_processed_pose_stamp=pose['stamp']
        self._current_pose_dt=dt
        dt_control=dt if .001<=dt<=.20 else .02
        if self.state==self.STATE_APPROACH:
            crossing=self.start_line_crossing(self.prev_processed_pose,pose)
            if crossing is not None:self.begin_old_task(crossing)
            else:
                dx=pose['x']-self.start_x;dy=pose['y']-self.start_y
                cross=-math.sin(self.theta_0_nom)*dx+math.cos(self.theta_0_nom)*dy
                desired=self.theta_0_nom-self.approach_line_gain*cross
                omega=self.sat(self.approach_heading_gain*self.normalize_angle(desired-pose['yaw']),
                               -self.approach_omega_max,self.approach_omega_max)
                self.apply_outer_command(omega/self.V,dt_control,pose,{},'APPROACH')
        if self.state==self.STATE_OLD_TASK:
            elapsed=(pose['stamp']-self.experiment_start_time).to_sec()
            if self.cfg['auto_task'] and not self._auto_sent and elapsed>=self.cfg['auto_task_time_s']:
                self._auto_sent=True
                data=dict(task_id='automatic_handover',target_x=self.cfg['target_marker_x_m'],
                    target_y=self.cfg['target_marker_y_m'],theta_f_deg=self.cfg['target_heading_deg'],
                    deadline_from_start_s=self.cfg['absolute_deadline_from_start_s'])
                # Record actual receipt, not the ideal scheduled tick. The
                # deadline stays anchored to the measured experiment start.
                request=self.make_request(data,rospy.Time.now().to_sec())
                with self.task_lock:
                    if self._pending_task is None:self._pending_task=request
            with self.task_lock:request=self._pending_task;self._pending_task=None
            if request is not None:
                self.event('TASK_RECEIVED',request=request)
                self.try_activate(request,pose)
            if self.state==self.STATE_OLD_TASK:
                if elapsed>self.cfg['old_task_timeout_s']:
                    self.abort('OLD_TASK_TIMEOUT');return False
                self.apply_outer_command(self.old_u,dt_control,pose,{},'OLD_TASK')
        elif self._pending_task is not None:
            with self.task_lock:self._pending_task=None
            self.event('TASK_REJECTED',reason='No additional handover is enabled in this one-task experiment.')
        if self.state in [self.STATE_GUIDANCE,self.STATE_TERMINAL_PNG,self.STATE_TERMINAL_HOLD,self.STATE_POST_T]:
            self.record_terminal_metrics(pose)
            t=(pose['stamp']-self.guidance_start_time).to_sec();remaining=self.deadline_sec-stamp
            vals=self.geometry_values(pose);R=vals['R'];z=vals['z'];chi=vals['chi_direct']
            vals.update(self.terminal_errors(pose,vals))
            previous_elapsed=self.last_guidance_elapsed;self.last_guidance_elapsed=t
            if self.chi_hat is not None and previous_elapsed is not None:
                self.chi_hat-=self.V*2*math.sin(vals['sigma']/2)**2*max(0.,t-previous_elapsed)
                vals['chi_hat']=self.chi_hat;vals['chi_gap']=self.chi_hat-chi
            self.min_chi_direct=min(self.min_chi_direct,chi)
            if math.isfinite(vals['chi_gap']):self.max_abs_chi_gap=max(self.max_abs_chi_gap,abs(vals['chi_gap']))
            if stamp>=self.deadline_sec+self.cfg['coast_after_deadline_s'] and self.crossing_reported:
                self.state=self.STATE_DONE;self.publish_cmd(0.,0.,dt_control,apply_slew=False)
                stopped=dict(vals);stopped.update(speed_ref=self.V,speed_cmd=0.,u_raw=0.,u_cmd=0.,omega_raw=0.,omega_cmd=0.)
                self.write_csv(rospy.Time.now(),pose,'DONE',t,stopped,True,dt)
                self.event('EXPERIMENT_COMPLETED');self.save_summary();return False
            if stamp>self.deadline_sec+self.cfg['late_crossing_timeout_s']:
                self.abort('LATE_TARGET_CROSSING_TIMEOUT');return False
            if self.state==self.STATE_GUIDANCE:
                if self.crossing_reported:
                    self.terminal_switch_time=t
                    self.event('TARGET_CROSSED_BEFORE_PNG',R=R,guidance_elapsed_s=t)
                    self.begin_heading_hold(pose,vals,t,'target_crossed_before_PNG')
                elif self.terminal_ready(vals,remaining):
                    self.begin_png(pose,vals,t)
                elif remaining<=0:self.begin_heading_hold(pose,vals,t,'deadline_reached_before_PNG')
                elif z<=0:
                    self.abort('BEARING_BRANCH_LOST',R=R,z=z,
                        heading_error_deg=vals['terminal_heading_error_deg'],
                        cross_track_m=vals['terminal_cross_track_m'],budget_gap_m=vals['terminal_budget_gap_m'])
                    return False
                elif chi<=0 and self.regularization_start_time is None:
                    self.abort('BUDGET_DOMAIN_LOST_BEFORE_REGULARIZATION',R=R,chi=chi);return False
                elif z>self.z0_nom+math.radians(.8):
                    self.abort('PHASE_ABOVE_SYNTHESIZED_DOMAIN',z=z);return False
            if self.state==self.STATE_TERMINAL_PNG:
                reason=self.png_exit_test(vals,remaining)
                if reason is not None:self.begin_heading_hold(pose,vals,t,reason)
            if self.state==self.STATE_GUIDANCE:
                fb=self.v15_control(R,z,chi,vals['sigma'],t);vals.update(fb)
                if self._first_guidance_command:
                    self._initial_angle_error=math.degrees(fb['e_sigma'])
                    self._initial_u_jump=fb['u_raw']-self._incoming_u
                    if abs(self._initial_u_jump)>1e-4:
                        self.abort('INITIAL_CURVATURE_NUMERICAL_MISMATCH',jump_1pm=self._initial_u_jump);return False
                    self.activation_publish_sec=rospy.Time.now().to_sec()
                self.apply_outer_command(fb['u_raw'],dt_control,pose,vals,'GUIDANCE_'+fb['control_mode'])
                if self._first_guidance_command:
                    self._initial_actuator_jump=self.last_omega_cmd-self._handover_before_cmd
                    self._first_guidance_command=False
                    self.event('HANDOVER_COMMAND_APPLIED',activation_publish_ros_time=self.activation_publish_sec,
                        outer_curvature_jump_1pm=self._initial_u_jump,actuator_yaw_command_jump_radps=self._initial_actuator_jump,
                        initial_angle_error_deg=self._initial_angle_error)
            elif self.state==self.STATE_TERMINAL_PNG:
                png=self.terminal_png_control(R,vals['sigma'],stamp);vals.update(png)
                self.apply_outer_command(png['u_raw'],dt_control,pose,vals,
                    'TERMINAL_PNG' if remaining>0 else 'PNG_LATE_MEASURE')
            else:
                hold=self.heading_hold_control(pose['yaw'],stamp)
                vals.update(hold);vals.update(terminal_hold=True)
                self.apply_outer_command(hold['u_raw'],dt_control,pose,vals,
                    'POST_T_MEASURE' if remaining<=0 else 'TERMINAL_HOLD')
                if remaining<=0:self.state=self.STATE_POST_T
        self.prev_processed_pose=dict(pose)
        if self.state==self.STATE_ABORT:return False
        return True

    def extra_values(self):
        stamp=self._log_pose['stamp'].to_sec() if self._log_pose else float('nan')
        start=self.experiment_start_time.to_sec() if self.experiment_start_time is not None else None
        elapsed=lambda value:(value-start if value is not None and start is not None else float('nan'))
        v=getattr(self,'_log_values',{})
        terminal_type={self.STATE_TERMINAL_PNG:'PNG',self.STATE_TERMINAL_HOLD:'HEADING_HOLD',
            self.STATE_POST_T:'HEADING_HOLD',self.STATE_GUIDANCE:'PHASE_FIELD'}.get(self.state,'OTHER')
        return [elapsed(stamp),self.current_task_id,self.task_receive_sec,elapsed(self.task_receive_sec),
            self.activation_pose_sec,self.activation_publish_sec,elapsed(self.activation_pose_sec),
            self.deadline_sec,elapsed(self.deadline_sec),self.deadline_sec-stamp if self.deadline_sec is not None else float('nan'),
            self._incoming_u,self._admission_pass,self._Tminus,self._Tplus,self.a_star,self.b_star,
            self._synthesis_ms,self._synthesis_age,self._initial_angle_error,self._initial_u_jump,self._initial_actuator_jump,
            self.target_x,self.target_y,math.degrees(self.theta_f),int(self.crossing_reported),int(self.deadline_metrics is not None),
            self.sigma_law,self.abort_reason,self.VERSION,terminal_type,int(self.state==self.STATE_TERMINAL_PNG),
            self.png_N,v.get('png_elapsed_s',float('nan')),v.get('png_blend_mu',float('nan')),
            v.get('u_png_raw',float('nan')),v.get('png_range_used_m',float('nan')),
            int(v.get('png_range_regularized',False)),v.get('terminal_heading_error_deg',float('nan')),
            v.get('terminal_cross_track_m',float('nan')),v.get('terminal_budget_gap_m',float('nan')),
            int(self.heading_hold_start_sec is not None),self.png_exit_reason,
            v.get('heading_hold_elapsed_s',float('nan')),v.get('heading_hold_blend_mu',float('nan')),
            v.get('u_heading_hold_target',float('nan')),v.get('heading_hold_rate_feedback_radps',float('nan')),
            self.projected_crossing_error(v) if 'd_parallel' in v else float('nan')]

    def abort(self,reason,**details):
        self.abort_reason=reason;self.state=self.STATE_ABORT
        self.publish_cmd(0.,0.,.02,apply_slew=False)
        self.event('EXPERIMENT_ABORTED',reason=reason,**details)
        rospy.logerr('Handover experiment aborted: %s',reason);self.save_summary()

    def save_summary(self):
        result=clean_json(dict(state='DONE' if self.state==self.STATE_DONE else ('ABORT' if self.state==self.STATE_ABORT else 'INCOMPLETE'),
            abort_reason=self.abort_reason,configuration=self.cfg,task_id=self.current_task_id,controller_version=self.VERSION,
            experiment_start_ros_time=self.experiment_start_time.to_sec() if self.experiment_start_time is not None else None,
            task_receive_ros_time=self.task_receive_sec,activation_pose_stamp=self.activation_pose_sec,
            activation_publish_ros_time=self.activation_publish_sec,absolute_deadline_ros_time=self.deadline_sec,
            initial_angle_error_deg=self._initial_angle_error,initial_curvature_jump_raw_1pm=self._initial_u_jump,
            initial_actuator_command_jump_radps=self._initial_actuator_jump,synthesis_time_ms=self._synthesis_ms,
            synthesis_pose_age_s=self._synthesis_age,deadline_metrics=self.deadline_metrics,crossing_metrics=self.crossing_metrics,
            peak_look_deg=math.degrees(self.peak_abs_sigma),peak_outer_curvature_ref_1pm=self.peak_abs_u_raw,
            peak_full_process_outer_curvature_ref_1pm=self.full_peak_outer_curvature,
            peak_limited_curvature_ref_1pm=self.peak_abs_u_cmd,peak_actual_curvature_est_1pm=self.peak_abs_u_actual_est,
            curvature_saturation_samples=self.hard_sat_sample_count,curvature_saturation_duration_s=self.hard_sat_time,
            peak_actuator_yaw_command_radps=self.peak_abs_omega_actuator,
            max_pose_age_s=self.max_pose_age,stale_loop_count=self.stale_loop_count,
            terminal_png=dict(entry=self.png_entry,N=self.png_N,blend_time_s=self.png_blend_time,
                denominator_floor_m=self.png_range_floor,samples=self.png_sample_count,
                saturation_samples=self.png_saturation_count,range_regularized_samples=self.png_regularized_count,
                minimum_range_m=self.png_min_range,peak_unblended_demand_1pm=self.png_peak_raw_curvature,
                peak_geometric_look_deg=math.degrees(self.png_peak_sigma),
                end_pose_stamp=self.png_end_sec,
                note='Practical PNG tail; exact terminal heading/time and full-execution FOV are not certified by the Bernstein admission test.'),
            terminal_heading_hold=dict(entry=self.heading_hold_entry,
                exit_range_m=self.png_exit_range,guard_range_m=self.png_guard_range,
                heading_error_limit_deg=math.degrees(self.png_exit_heading_limit),
                cross_track_limit_m=self.png_exit_cross_track_limit,
                predicted_marker_crossing_error_limit_m=self.png_exit_projected_limit,
                heading_gain=self.terminal_heading_gain,yaw_damping=self.hold_yaw_damping,
                nominal_blend_time_s=self.hold_blend_time,PNG_reentry_allowed=False,
                note='Practical state-gated heading tail. Fixed deadline and measured target-plane metrics are unchanged.'),
            FOV_statistics=dict(peak_geometric_predeadline_deg=math.degrees(self.raw_predeadline_peak_sigma),
                peak_phase_field_deg=math.degrees(self.phase_field_peak_sigma),
                first_pre_crossing_violation=self.first_pre_crossing_fov_violation,
                pre_crossing_violation_samples=self.pre_crossing_fov_violation_samples,
                note='Raw geometric sigma remains logged after crossing. Legacy peak_look_deg excludes post-crossing samples.'),
            profile=self.solution.metadata() if self.solution is not None else None))
        with open(self.log_stem+'_summary.json','w') as f:json.dump(result,f,indent=2,allow_nan=False)
        return result

    def shutdown_hook(self):
        if self._closed:return
        try:
            self.publish_cmd(0.,0.,.02,apply_slew=False);self.save_summary()
        finally:
            self._closed=True
            if not self.csv_file.closed:self.csv_file.flush();self.csv_file.close()
            if not self.event_file.closed:self.event_file.flush();self.event_file.close()

    def run(self):
        try:
            msg=rospy.wait_for_message(self.cfg['pose_topic'],PoseStamped,timeout=8.)
            self.pose_callback(msg)
            pose=self.snapshot_pose()
            if self.start_plane_coordinate(pose)>=-.02:
                self.abort('INITIAL_MARKER_NOT_BEHIND_START_PLANE');return
            while not rospy.is_shutdown():
                try:
                    if not self.step():break
                except Exception as exc:
                    self.abort('CONTROL_EXCEPTION',exception=str(exc));break
                self.rate.sleep()
        except rospy.ROSException as exc:
            self.abort('NO_INITIAL_NOKOV_MESSAGE',exception=str(exc))
        finally:self.shutdown_hook()

    @staticmethod
    def sat(x, lo, hi):
        return max(lo, min(hi, x))

    @staticmethod
    def normalize_angle(a):
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def slew_limit(self, x, x_last, rate, dt):
        dx = self.sat(x - x_last, -rate * dt, rate * dt)
        return x_last + dx

    def pose_callback(self, msg):
        # Use the measurement timestamp if it is valid and compatible with the
        # local ROS clock.  Otherwise fall back to callback receive time.
        rx_time = rospy.Time.now()
        stamp = msg.header.stamp
        source = 'header'
        if stamp is None or stamp.to_sec() <= 0.0:
            stamp = rx_time
            source = 'rx'
        else:
            age = (rx_time - stamp).to_sec()
            if age < -0.05 or age > 1.0:
                rospy.logwarn_throttle(2.0,
                    'NOKOV header stamp is incompatible with ROS clock (age=%.3f s); using receive time.',
                    age)
                stamp = rx_time
                source = 'rx_fallback'

        q = msg.pose.orientation
        _, _, yaw = tf.transformations.euler_from_quaternion(
            (q.x, q.y, q.z, q.w))
        yaw = self.normalize_angle(yaw)

        with self.pose_lock:
            self.current_x = msg.pose.position.x
            self.current_y = msg.pose.position.y
            self.current_yaw = yaw
            self.pose_received = True
            self.pose_seq += 1
            self.last_pose_stamp = stamp
            self.last_pose_rx_time = rx_time
            self.pose_stamp_source = source

    def snapshot_pose(self):
        with self.pose_lock:
            if not self.pose_received:
                return None
            return {
                'x': self.current_x,
                'y': self.current_y,
                'yaw': self.current_yaw,
                'stamp': self.last_pose_stamp,
                'rx_time': self.last_pose_rx_time,
                'seq': self.pose_seq,
                'stamp_source': self.pose_stamp_source,
            }

    def odom_callback(self, msg):
        self.actual_speed = math.hypot(msg.twist.twist.linear.x,
                                       msg.twist.twist.linear.y)
        omega_meas = float(msg.twist.twist.angular.z)
        now = rospy.Time.now()

        if math.isfinite(omega_meas):
            if (not self.yaw_rate_filter_initialized or
                    self.last_odom_rx_time is None):
                self.yaw_rate_filt = omega_meas
                self.yaw_rate_filter_initialized = True
            else:
                dt = max(0.0, (now - self.last_odom_rx_time).to_sec())
                if dt <= 0.0 or dt > 0.5:
                    self.yaw_rate_filt = omega_meas
                else:
                    alpha = dt / (self.yaw_rate_filter_tau + dt)
                    self.yaw_rate_filt += alpha * (omega_meas - self.yaw_rate_filt)
            self.actual_yaw_rate = omega_meas

        self.last_odom_rx_time = now
        self.odom_received = True

    def kinematic_point_from_marker(self, x_marker, y_marker, yaw):
        """Map raw NOKOV marker pose to the calibrated virtual kinematic point."""
        x_kin = x_marker - self.d_eff * math.cos(yaw)
        y_kin = y_marker - self.d_eff * math.sin(yaw)
        return x_kin, y_kin

    def geometry_from_pose(self, x_marker, y_marker, yaw):
        """Paper relative geometry computed from the virtual kinematic point."""
        x_kin, y_kin = self.kinematic_point_from_marker(x_marker, y_marker, yaw)
        dx = self.target_kin_x - x_kin
        dy = self.target_kin_y - y_kin
        R = math.hypot(dx, dy)
        los = math.atan2(dy, dx)
        sigma = self.normalize_angle(yaw - los)
        lambda_e = self.normalize_angle(los - self.theta_f)
        z = self.s_branch * lambda_e
        return R, los, sigma, z

    def v15_control(self, R, z, chi, sigma, t):
        """V15 smooth blend between budget and terminal profile realizations.

        The original budget realization is active for chi/R >= rho_chi_high.
        The profile realization is active for chi/R <= rho_chi_low. After the
        profile mode is reached once, it is latched for the rest of the run.
        """
        if R <= 0.0 or z <= 0.0:
            raise ValueError('V15 controller requires R,z > 0')

        rho_chi = chi / R
        prof = self.terminal_profile_control(R, z, sigma)

        if self.profile_mode_latched:
            mu = 1.0
            mode = 'PROFILE'
            budget = None
        else:
            if chi <= 0.0:
                # If the smooth regularization band was already entered on a
                # previous fresh pose, a subsequent tiny negative chi is a
                # terminal conditioning event. Complete and latch profile mode
                # without evaluating the singular budget realization.
                if self.regularization_start_time is not None:
                    mu = 1.0
                    mode = 'PROFILE'
                    budget = None
                    self.profile_mode_latched = True
                    if self.profile_latch_time is None:
                        self.profile_latch_time = t
                        rospy.logwarn(
                            'V15 PROFILE mode FORCE-LATCHED at t=%.3f s after chi crossed zero: '
                            'rho_chi=%.5f, chi=%+.5f m, R=%.3f m',
                            t, rho_chi, chi, R)
                else:
                    raise ValueError('chi <= 0 before entering V15 regularization band')
            else:
                if rho_chi >= self.rho_chi_high:
                    mu = 0.0
                    mode = 'BUDGET'
                elif rho_chi <= self.rho_chi_low:
                    mu = 1.0
                    mode = 'PROFILE'
                else:
                    r = ((self.rho_chi_high - rho_chi) /
                         (self.rho_chi_high - self.rho_chi_low))
                    r = self.sat(r, 0.0, 1.0)
                    mu = r * r * (3.0 - 2.0 * r)
                    mode = 'BLEND'

                # Budget realization is only evaluated while chi>0.
                budget = self.feedback_control(R, z, chi, sigma)

                if mu > 0.0 and self.regularization_start_time is None:
                    self.regularization_start_time = t
                    rospy.logwarn(
                        'V15 terminal regularization START at t=%.3f s: '
                        'rho_chi=%.5f, chi=%.4f m, R=%.3f m',
                        t, rho_chi, chi, R)

                if mu >= 1.0 - 1e-12:
                    self.profile_mode_latched = True
                    if self.profile_latch_time is None:
                        self.profile_latch_time = t
                        rospy.logwarn(
                            'V15 terminal PROFILE mode LATCHED at t=%.3f s: '
                            'rho_chi=%.5f, chi=%.4f m, R=%.3f m',
                            t, rho_chi, chi, R)

        # If already latched, compute the budget realization only when it is
        # mathematically valid, for diagnostics. It does not affect control.
        if budget is None and chi > 0.0:
            try:
                budget = self.feedback_control(R, z, chi, sigma)
            except Exception:
                budget = None

        if budget is not None:
            u_budget = budget['u_raw']
            h_budget = budget['h']
            e_budget = budget['e_sigma']
            kappa = budget['kappa']
            gamma = budget['gamma']
            q_c = budget['q_c']
        else:
            u_budget = float('nan')
            h_budget = float('nan')
            e_budget = float('nan')
            kappa, gamma = self.lookup_gain(z)
            q_c = float('nan')

        if mu <= 0.0:
            u_raw = u_budget
            h_active = h_budget
            e_active = e_budget
        elif mu >= 1.0:
            u_raw = prof['u_profile']
            h_active = prof['h_profile']
            e_active = prof['e_profile']
        else:
            u_raw = (1.0 - mu) * u_budget + mu * prof['u_profile']
            # h_active is diagnostic only; the actual command is the curvature
            # blend above. Blend the two phase angles on the shortest branch.
            dh = self.normalize_angle(prof['h_profile'] - h_budget)
            h_active = self.normalize_angle(h_budget + mu * dh)
            e_active = self.normalize_angle(sigma - h_active)

        u_cmd = self.sat(u_raw, -self.u_hard, self.u_hard)

        return {
            'rho_chi': rho_chi,
            'reg_mu': mu,
            'control_mode': mode,
            'kappa': kappa,
            'gamma': gamma,
            'q_c': q_c,
            'qd': prof['qd'],
            'dqdz': prof['dqdz'],
            'h_budget': h_budget,
            'e_budget': e_budget,
            'u_budget': u_budget,
            'h_profile': prof['h_profile'],
            'e_profile': prof['e_profile'],
            'u_profile': prof['u_profile'],
            'h': h_active,
            'e_sigma': e_active,
            'u_raw': u_raw,
            'u_cmd': u_cmd,
            'hard_sat': abs(u_cmd - u_raw) > 1e-10,
        }

    def terminal_heading_controller(self, yaw):
        yaw_err = self.normalize_angle(self.theta_f - yaw)
        omega = self.terminal_heading_gain * yaw_err-self.hold_yaw_damping*self.heading_hold_rate_feedback()
        omega = self.sat(omega, -self.omega_hard, self.omega_hard)
        return self.V_cmd_ff, omega

    def publish_cmd(self, v, omega, dt, apply_slew=True):
        # omega here is the LOW-LEVEL actuator command, not necessarily the
        # desired physical yaw rate.  Guidance limits the latter separately.
        omega = self.sat(omega, -self.omega_actuator_max, self.omega_actuator_max)
        if apply_slew:
            omega = self.slew_limit(omega, self.last_omega_cmd,
                                    self.omega_slew_limit, dt)
        cmd = Twist()
        cmd.linear.x = max(0.0, v)
        cmd.angular.z = omega
        self.cmd_pub.publish(cmd)
        self.last_v_cmd = cmd.linear.x
        self.last_omega_cmd = omega
        self.peak_abs_omega_actuator = max(self.peak_abs_omega_actuator, abs(omega))
        return omega

    def yaw_rate_servo(self, v, omega_des, dt):
        """Low-delay P + tightly bounded terminal integral yaw-rate servo.

        omega_des is the desired PHYSICAL yaw rate and is always limited by
        V_ref*u_max. The integral correction is enabled only in GUIDANCE after
        exact PROFILE mode has latched. Outside that region it smoothly leaks
        toward zero. Anti-windup freezes integration if actuator saturation
        would be driven further in the saturated direction.
        """
        omega_des = self.sat(omega_des, -self.omega_hard, self.omega_hard)
        now = rospy.Time.now()
        odom_age = float('inf')
        if self.last_odom_rx_time is not None:
            odom_age = max(0.0, (now - self.last_odom_rx_time).to_sec())

        servo_active = bool(self.odom_received and self.yaw_rate_filter_initialized
                            and odom_age <= self.odom_watchdog_s)
        if servo_active:
            omega_fb = self.yaw_rate_filt
            yaw_rate_error = omega_des - omega_fb
        else:
            omega_fb = self.yaw_rate_filt if self.yaw_rate_filter_initialized else float('nan')
            yaw_rate_error = float('nan')

        # Only the terminal PROFILE phase gets integral action. This preserves
        # the already-good early/budget execution and lets integral correct the
        # small persistent yaw-rate bias that caused z to close too early.
        integrator_active = bool(
            servo_active and
            self.state == self.STATE_GUIDANCE and
            self.profile_mode_latched and
            dt > 0.0
        )

        if integrator_active:
            self.yaw_integrator_active_count += 1
            i_candidate = self.omega_i + self.k_i_omega * yaw_rate_error * dt
            i_clamped = self.sat(i_candidate, -self.omega_i_max, self.omega_i_max)
            if abs(i_clamped - i_candidate) > 1e-12:
                self.yaw_integrator_clamp_count += 1

            # Conditional anti-windup: evaluate candidate command first. If it
            # would saturate and the present error asks for still more command
            # in the same direction, freeze the integral for this sample.
            pre_candidate = omega_des + self.k_omega * yaw_rate_error + i_clamped
            sat_candidate = self.sat(pre_candidate,
                                     -self.omega_actuator_max,
                                     self.omega_actuator_max)
            drives_further = (
                abs(pre_candidate - sat_candidate) > 1e-12 and
                ((pre_candidate > self.omega_actuator_max and yaw_rate_error > 0.0) or
                 (pre_candidate < -self.omega_actuator_max and yaw_rate_error < 0.0))
            )
            if not drives_further:
                self.omega_i = i_clamped
        else:
            # Smoothly bleed any stored integral when not in active profile
            # servo, so terminal hold/post-T cannot inherit stale bias.
            if dt > 0.0 and self.omega_i_leak_tau > 1e-6:
                decay = math.exp(-dt / self.omega_i_leak_tau)
                self.omega_i *= decay
            else:
                self.omega_i = 0.0

        if servo_active:
            omega_pre = omega_des + self.k_omega * yaw_rate_error + self.omega_i
        else:
            # No trustworthy feedback: use unity feedforward and clear integral.
            omega_pre = omega_des
            self.omega_i = 0.0

        omega_limited = self.sat(omega_pre,
                                 -self.omega_actuator_max,
                                 self.omega_actuator_max)
        servo_saturated = abs(omega_limited - omega_pre) > 1e-10
        if servo_saturated:
            self.yaw_servo_sat_count += 1

        # V15 deliberately removes V10's one-sided growth limiter. The limiter
        # was active for many samples and added lag exactly when terminal yaw
        # rate needed to increase.
        omega_cmd = self.publish_cmd(v, omega_limited, dt, apply_slew=False)
        self.peak_abs_omega_i = max(self.peak_abs_omega_i, abs(self.omega_i))

        u_actual_est = (omega_fb / self.V
                        if math.isfinite(omega_fb) and self.V > 1e-9
                        else float('nan'))
        if math.isfinite(u_actual_est):
            self.peak_abs_u_actual_est = max(self.peak_abs_u_actual_est,
                                             abs(u_actual_est))

        return {
            'omega_des': omega_des,
            'omega_servo_pre': omega_pre,
            'omega_cmd': omega_cmd,
            'omega_odom': self.actual_yaw_rate,
            'omega_odom_filt': omega_fb,
            'yaw_rate_error': yaw_rate_error,
            'omega_integral_term': self.omega_i,
            'yaw_integrator_active': integrator_active,
            'u_actual_est': u_actual_est,
            'odom_age': odom_age,
            'yaw_servo_active': servo_active,
            'yaw_servo_saturated': servo_saturated,
        }

    def republish_last_cmd(self):
        """Re-publish the previous command without advancing controller state."""
        cmd = Twist()
        cmd.linear.x = max(0.0, self.last_v_cmd)
        cmd.angular.z = self.last_omega_cmd
        self.cmd_pub.publish(cmd)

    def publish_scalar_telemetry(self, vals):
        for name, value in vals.items():
            pub = self.pubs.get(name)
            if pub is not None and value is not None and math.isfinite(value):
                pub.publish(Float64(value))

    def log_hold_row(self, now, pose, pose_dt):
        """Log a 50-Hz loop iteration with no new pose/control update."""
        self.stale_loop_count += 1
        if self.guidance_start_time is not None:
            # IMPORTANT: use the pose timestamp, not wall-clock now.  This value
            # therefore remains frozen while the pose is stale.
            t_pose = max(0.0, (pose['stamp'] - self.guidance_start_time).to_sec())
        else:
            t_pose = -1.0
        vals = dict(self.last_control_vals)
        self.write_csv(now, pose, 'HOLD_NO_NEW_POSE', t_pose, vals, False, pose_dt)

    def write_csv(self, now, pose, state_name, t_guidance, vals,
                  fresh_pose, pose_dt):
        self._log_pose=pose;self._log_values=vals
        if fresh_pose:pose_dt=self._current_pose_dt
        pose_age = max(0.0, (now - pose['stamp']).to_sec())
        self.max_pose_age = max(self.max_pose_age, pose_age)
        if fresh_pose and math.isfinite(pose_dt):
            self.max_pose_dt = max(self.max_pose_dt, pose_dt)

        x_kin, y_kin = self.kinematic_point_from_marker(pose['x'], pose['y'], pose['yaw'])

        row = [
            now.to_sec(), pose['stamp'].to_sec(), pose_age, pose_dt,
            int(bool(fresh_pose)), pose['seq'], pose['stamp_source'],
            state_name, t_guidance,
            pose['x'], pose['y'], math.degrees(pose['yaw']), x_kin, y_kin, self.d_eff,
            self.actual_speed, vals.get('speed_ref', self.V), vals.get('speed_cmd', self.last_v_cmd),
            vals.get('R', float('nan')),
            math.degrees(vals['los']) if 'los' in vals else float('nan'),
            math.degrees(vals['sigma']) if 'sigma' in vals else float('nan'),
            math.degrees(vals['z']) if 'z' in vals else float('nan'),
            vals.get('S_cmd', float('nan')),
            vals.get('chi_used', float('nan')),
            vals.get('chi_direct', float('nan')),
            vals.get('chi_hat', float('nan')),
            vals.get('chi_gap', float('nan')),
            vals.get('rho_chi', float('nan')),
            vals.get('reg_mu', float('nan')),
            vals.get('control_mode', ''),
            vals.get('kappa', float('nan')),
            vals.get('gamma', float('nan')),
            vals.get('q_c', float('nan')),
            vals.get('qd', float('nan')),
            vals.get('dqdz', float('nan')),
            math.degrees(vals['h_budget']) if 'h_budget' in vals and math.isfinite(vals['h_budget']) else float('nan'),
            math.degrees(vals['e_budget']) if 'e_budget' in vals and math.isfinite(vals['e_budget']) else float('nan'),
            vals.get('u_budget', float('nan')),
            math.degrees(vals['h_profile']) if 'h_profile' in vals and math.isfinite(vals['h_profile']) else float('nan'),
            math.degrees(vals['e_profile']) if 'e_profile' in vals and math.isfinite(vals['e_profile']) else float('nan'),
            vals.get('u_profile', float('nan')),
            math.degrees(vals['h']) if 'h' in vals and math.isfinite(vals['h']) else float('nan'),
            math.degrees(vals['e_sigma']) if 'e_sigma' in vals and math.isfinite(vals['e_sigma']) else float('nan'),
            vals.get('u_raw', float('nan')),
            vals.get('u_cmd', float('nan')),
            vals.get('omega_raw', float('nan')),
            vals.get('omega_cmd', self.last_omega_cmd),
            vals.get('omega_des', float('nan')),
            vals.get('omega_servo_pre', float('nan')),
            vals.get('omega_odom', self.actual_yaw_rate),
            vals.get('omega_odom_filt', self.yaw_rate_filt if self.yaw_rate_filter_initialized else float('nan')),
            vals.get('yaw_rate_error', float('nan')),
            vals.get('u_actual_est', float('nan')),
            vals.get('odom_age', float('nan')),
            int(vals.get('yaw_servo_active', False)),
            int(vals.get('yaw_servo_saturated', False)),
            vals.get('omega_integral_term', self.omega_i),
            int(vals.get('yaw_integrator_active', False)),
            vals.get('fov_margin_deg', float('nan')), 
            vals.get('curvature_margin', float('nan')),
            int(vals.get('paper_fov_violation', False)),
            int(vals.get('paper_u_violation', False)),
            int(vals.get('hard_sat', False)),
            int(vals.get('terminal_hold', False)),
        ]
        self.csv_writer.writerow(row+self.extra_values())
        self.csv_rows_since_flush += 1
        if self.csv_rows_since_flush >= 25:
            self.csv_file.flush()
            self.csv_rows_since_flush = 0


def check_default_task():
    """Pure offline synthesis using an ideal old-task arc; never publishes ROS."""
    c=DEFAULT_CONFIG
    V=c['speed_ref_mps'];d=c['kinematic_offset_m']
    theta=math.radians(c['start_heading_deg']);u=c['incoming_curvature_1pm']
    duration=c['auto_task_time_s'];theta_a=theta+V*u*duration
    marker=np.array([c['start_marker_x_m'],c['start_marker_y_m']])
    kin=marker-d*np.array([math.cos(theta),math.sin(theta)])
    if abs(u)>1e-12:
        kin+=np.array([math.sin(theta_a)-math.sin(theta),math.cos(theta)-math.cos(theta_a)])/u
    else:
        kin+=V*duration*np.array([math.cos(theta),math.sin(theta)])
    marker_a=kin+d*np.array([math.cos(theta_a),math.sin(theta_a)])
    synth=BernsteinHandover(V,c['bernstein_degree'],c['terminal_order_kf'],
        c['subinterval_count'],c['fov_limit_deg'],d,c['phase_grid_points'],c['lut_points'])
    try:
        sol=synth.solve(marker_a,theta_a,[c['target_marker_x_m'],c['target_marker_y_m']],
            math.radians(c['target_heading_deg']),u,
            c['absolute_deadline_from_start_s']-duration,
            c['curvature_reference_1pm'],c['require_nominal_xy_increasing'])
    except AdmissionError as exc:
        print(json.dumps(clean_json(dict(admitted=False,details=exc.details)),indent=2))
        return 2
    result=dict(offline_only=True,admitted=True,controller_version=MotionBudgetHandover.VERSION,
        staging_marker_m=(marker-.22*np.array([math.cos(theta),math.sin(theta)])).tolist(),
        start_marker_m=marker.tolist(),start_heading_deg=c['start_heading_deg'],
        old_task_duration_s=duration,handover_marker_m=marker_a.tolist(),
        handover_heading_deg=math.degrees(theta_a),
        deadline_from_measured_start_s=c['absolute_deadline_from_start_s'],
        admitted_deadline_from_start_s=[duration+sol.T_minus,duration+sol.T_plus],
        target_marker_m=[c['target_marker_x_m'],c['target_marker_y_m']],
        target_heading_deg=c['target_heading_deg'],profile=sol.metadata(),
        note='Ideal old-task arc only. Actual admission uses the measured pose and fixed deadline.')
    print(json.dumps(clean_json(result),ensure_ascii=False,indent=2,allow_nan=False))
    return 0


def main():
    parser=argparse.ArgumentParser(description='单文件 ROS 1 定时定姿态任务交接实验')
    parser.add_argument('--check',action='store_true',help='仅离线检查默认任务，不连接 ROS，不驱动车辆')
    args,unknown=parser.parse_known_args()
    if args.check:
        if unknown:parser.error('Unknown --check arguments: '+' '.join(unknown))
        return check_default_task()
    try:
        load_ros()
    except ImportError as exc:
        print('ROS 1 environment is unavailable: %s. Source your ROS/workspace setup before running.'%exc,file=sys.stderr)
        print('Offline task check: python3 handover.py --check',file=sys.stderr)
        return 1
    try:
        MotionBudgetHandover().run()
    except rospy.ROSInterruptException:
        pass
    return 0


if __name__=='__main__':
    sys.exit(main())

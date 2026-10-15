#!/usr/bin/env python3
# coding: utf-8

"""
Automatica hardware experiment A3: pose-synchronous motion-budget
phase-field control with a calibrated virtual kinematic point and smooth
terminal phase regularization.

Physical experiment operation is unchanged
------------------------------------------
1) Place the car near marker pose (x_m,y_m) ~= (2.0,-1.5) m,
   heading ~= 180 deg.
2) The node runs the staging controller first.
3) Timing and paper guidance start ONLY when the RAW NOKOV marker crosses
   x_m = 1.5 m in the decreasing-x direction.
4) The physical terminal gate is still the RAW marker line y_m = 1.5 m,
   with desired marker point (-1.5,1.5) m and heading 90 deg.

Virtual kinematic point
-----------------------
The paper model requires the controlled position to be a point whose velocity
is aligned with body heading.  V3 hardware data identified an effective
longitudinal marker-to-kinematic-point offset d_eff ~= 0.065 m.  Therefore the
controller uses

    p_c = p_m - d_eff*[cos(theta), sin(theta)]^T,

where p_m is the raw NOKOV marker position.  This is an experimentally
identified *effective kinematic-point offset*; it need not be interpreted as a
physically measured marker-to-axle distance.

The physical marker start/terminal poses remain
    marker start:    ( 1.5,-1.5), theta0 = 180 deg
    marker terminal: (-1.5, 1.5), thetaf =  90 deg
while the corresponding nominal virtual-point poses are
    p_c0 = ( 1.565,-1.500) m,
    p_cf = (-1.500, 1.435) m.

Prescribed task and constraints
-------------------------------
    V_ref   = 0.400 m/s   (physical/kinematic speed used by theory)
    V_cmd   = 0.414 m/s   (calibrated actuator feedforward command)
    T       = 12.0 s
    sigma_F = 55 deg
    u_max   = 0.50 1/m

A3 retains the V8 phase synthesis (k_f=2.50) and the V10 low-delay yaw-rate feedback,
then removes the command-growth limiter and adds a tightly bounded integral correction
ONLY after exact profile mode has been latched. The intent is to remove persistent
yaw-rate bias in the terminal phase without perturbing the already successful early motion:
A3 keeps the V11 control stack unchanged and only advances the final
hardware-only handoff to R<=0.26 m, based on the observed terminal
near-singularity in the final few decimeters.  The handoff is distance-only:
no additional z threshold is required.
    k_f = 2.50, so nu_f=(3-k_f)/(k_f-2)=1 and nominal terminal
    curvature decays linearly in remaining time.  The resulting nominal
    peak curvature is about 0.37019 1/m (Psi*=0.74038), providing materially
    more hardware margin while keeping T, V, geometry, constraints, and the
    V7 feedback/regularization architecture unchanged.

The Bernstein phase family has been RE-SYNTHESIZED for the virtual-point
geometry.  The online paper controller is

    q_c = kappa_d(z)*chi/(R*z)
    h   = 2*s*atan(q_c)
    u   = Dh*F - sin(sigma)/R - k_sigma*e_sigma

with R, lambda, sigma, z, and chi all computed from the virtual kinematic point.
No Cartesian trajectory is replayed online.

Pose-synchronous execution from V3/V4 is retained: S(t), R(t), and all relative
states are evaluated at the same fresh NOKOV measurement timestamp. If the
50-Hz main loop has no new pose, the previous command is merely re-published.

A3 hardware-margin synthesis, exact terminal regularization, and bounded PI yaw-rate inner loop
-----------------------------------------------------
The exact motion-budget realization becomes numerically ill-conditioned when
chi/R is small because its Jacobian contains 1/chi. A3 keeps the exact
state-dependent terminal phase realization from V5, but starts the transition
earlier. Define rho_chi = chi/R and

    rho_H = 0.03,  rho_L = 0.02.

For rho_chi >= rho_H, the original budget field is used. For
rho_chi <= rho_L, the controller uses the exact terminal phase realization

    h_d(z) = 2*s*atan(q_d(z)),
    u_P = -2*q_d'(z)*sin(sigma)/(R*(1+q_d(z)^2))
          - sin(sigma)/R - k_sigma*(sigma-h_d).

This realization preserves e_sigma,ell = -k_sigma*e_sigma off the nominal
matched profile and therefore retains the terminal phase-closing feedback
property that the nominal-curvature replay used in V6 did not preserve. The
two realizations coincide on the nominal matched solution and are blended by a
cubic smoothstep in the intermediate band. Once fully in profile mode, that
mode is latched for the rest of the run.

Finally, the physical guidance command is hard-limited to the paper curvature
bound

    u_cmd = sat(u_raw, -u_max, +u_max),  u_max = 0.5 1/m.

The unsaturated u_raw is always logged, together with saturation activation
and duration, so nominal-profile guarantees and practical off-manifold safety
remain clearly distinguishable.

A3 transient disturbance experiment
----------------------------------
A3 keeps the complete A1/A3 constant-speed controller unchanged except for
a robust distance-only terminal handoff at R<=0.26 m.  To create a repeatable
off-profile perturbation, an actuator-side
yaw-rate bias is injected only during

    4.0 <= t < 4.4 s,    omega_dist = +0.05 rad/s.

The disturbance is added after the nominal yaw-rate servo output and before the
final actuator clamp.  Because the nominal turn is negative during this window,
the positive bias temporarily weakens the turn and drives the vehicle away from
the nominal phase evolution.  The disturbance is then removed abruptly and the
original controller recovers autonomously.  All disturbance terms are logged
separately from the theoretical/commanded curvature variables.
"""

import csv
import math
import os
import threading
from datetime import datetime

import numpy as np
import rospy
import tf
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64


class MotionBudgetPhaseFieldA3:
    STATE_APPROACH = 0
    STATE_GUIDANCE = 1
    STATE_TERMINAL_HOLD = 2
    STATE_POST_T = 3
    STATE_DONE = 4
    STATE_ABORT = 5

    def __init__(self):
        rospy.init_node('motion_budget_phase_field_a3', anonymous=True)

        # ================================================================
        # 1) Physical marker task + calibrated virtual kinematic point
        # ================================================================
        # RAW NOKOV marker terminal pose / physical gate definition.
        self.target_x = -1.5
        self.target_y = 1.5
        self.theta_f = math.radians(90.0)

        # RAW NOKOV marker start-line pose.
        self.start_x = 1.5
        self.start_y = -1.5
        self.theta_0_nom = math.radians(180.0)
        self.start_direction = -1.0  # decreasing marker x

        # Effective longitudinal offset identified from the V3 hardware log.
        # Controller position: p_c = p_marker - d_eff*[cos(theta),sin(theta)].
        # IMPORTANT: changing this value requires re-synthesizing a*, b*, and
        # the phase-field LUT below.
        self.d_eff = 0.065  # m

        # Nominal virtual-point start/terminal locations corresponding to the
        # same physical marker poses.
        self.start_kin_x = self.start_x - self.d_eff * math.cos(self.theta_0_nom)
        self.start_kin_y = self.start_y - self.d_eff * math.sin(self.theta_0_nom)
        self.target_kin_x = self.target_x - self.d_eff * math.cos(self.theta_f)
        self.target_kin_y = self.target_y - self.d_eff * math.sin(self.theta_f)

        # Paper/kinematic speed used in S(t), omega=v*u, and all theory.
        self.V = 0.40
        # Independent straight-line calibration: actuator command 0.414 m/s
        # realizes approximately 0.400 m/s physical ground speed.
        self.V_cmd_ff = 0.414
        self.T = 12.0
        self.S0 = self.V * self.T

        # Paper process constraints.
        self.sigma_F = math.radians(55.0)
        self.u_max_paper = 0.50  # 1/m

        # ================================================================
        # 2) A3 phase-template design inherited from A1/A3 for the virtual point
        # ================================================================
        self.n_bern = 11
        self.k_f = 2.50
        self.a_f = 1.0 / (2.0 * (self.k_f - 2.0))

        dx0 = self.target_kin_x - self.start_kin_x
        dy0 = self.target_kin_y - self.start_kin_y
        self.R0_nom = math.hypot(dx0, dy0)
        self.lambda0_nom = math.atan2(dy0, dx0)
        self.sigma0_nom = self.normalize_angle(self.theta_0_nom - self.lambda0_nom)
        lambda_e0_nom = self.normalize_angle(self.lambda0_nom - self.theta_f)
        self.s_branch = +1.0 if lambda_e0_nom > 0.0 else -1.0
        self.z0_nom = self.s_branch * lambda_e0_nom

        self.q0 = math.tan(0.5 * self.s_branch * self.sigma0_nom)
        self.qF = math.tan(0.5 * self.sigma_F)
        self.chi0_nom = self.S0 - self.R0_nom

        # High-accuracy re-synthesis for d_eff=0.065 m, V=0.4 m/s, T=12 s,
        # sigma_F=55 deg, u_max=0.5 1/m, n=11, k_f=2.50.
        self.a_star = -0.1462683100
        self.b_star = +0.1616814900
        self.bT_left = -0.1869500000
        self.bT_right = +0.2388390000

        # Expected nominal certificate values for startup diagnostics.
        self.nominal_peak_sigma_deg = 44.01157
        self.nominal_peak_u = 0.370190784
        self.nominal_psi = self.nominal_peak_u / self.u_max_paper

        # ================================================================
        # 3) Transverse feedback and hardware safety layer
        # ================================================================
        # A3 uses the same nominal matched start as A1; linear regulation is
        # deliberately mild and does not alter the nominal matched execution.
        self.k_sigma = 1.0  # 1/m, v_sigma = -k_sigma * e_sigma

        # A3 practical safety layer. The nominal certificate applies to the
        # matched synthesized profile, while off-manifold hardware execution is
        # physically limited to the same curvature authority. u_raw is logged
        # before this limiter so saturation is never hidden.
        self.u_hard = self.u_max_paper  # 1/m
        # Desired PHYSICAL yaw-rate limit implied by the paper curvature bound.
        self.omega_hard = self.V * self.u_max_paper  # 0.20 rad/s at V=0.4 m/s

        # A3 yaw-rate inner loop. omega_des is the desired PHYSICAL yaw rate.
        # Keep the low-delay P feedback from V10, remove the growth limiter,
        # and add a SMALL bounded integral correction only in latched PROFILE
        # mode. This targets the persistent terminal yaw-rate bias without
        # changing the early/budget-phase execution.
        self.k_omega = 0.12
        self.k_i_omega = 0.20          # 1/s; omega_i_dot = k_i_omega * e_omega
        self.omega_i_max = 0.018       # rad/s; hard bound on integral contribution
        self.omega_i_leak_tau = 0.50   # s; bleed integral outside active profile servo
        self.yaw_rate_filter_tau = 0.025  # s, low-delay LPF on odom angular.z
        self.odom_watchdog_s = 0.15
        self.omega_actuator_max = 0.24  # rad/s, actuator-command limit
        self.omega_slew_limit = 2.0     # rad/s^2, approach-mode slew only
        self.last_omega_cmd = 0.0
        self.omega_i = 0.0
        self.yaw_integrator_clamp_count = 0
        self.yaw_integrator_active_count = 0
        self.peak_abs_omega_i = 0.0

        # ================================================================
        # A3 repeatable actuator-side transient disturbance
        # ================================================================
        # Injected AFTER the nominal yaw-rate servo and BEFORE the final
        # actuator clamp.  Positive sign opposes the nominal negative turn
        # around t=4 s, creating a controlled off-profile perturbation.
        self.disturb_t0 = 4.0             # s after x=1.5 crossing
        self.disturb_t1 = 4.4             # s; half-open interval [t0,t1)
        self.disturb_omega = +0.05        # rad/s
        self.disturbance_active_count = 0
        self.disturbance_actuator_sat_count = 0
        self.disturbance_started_logged = False
        self.disturbance_ended_logged = False
        self.peak_abs_omega_disturbance = 0.0

        # ================================================================
        # 4) Staging controller before x=1.5 crossing
        # ================================================================
        self.approach_y_ref = self.start_y
        self.approach_heading_ref = self.theta_0_nom
        self.approach_line_gain = 0.8  # rad/m
        self.approach_heading_gain = 1.2  # 1/s
        self.approach_omega_max = self.omega_hard  # rad/s

        # Start-line quality checks. Because A1 is designed around a matched
        # initial geometry, reject a poor crossing BEFORE spending a run.
        self.start_y_warn = 0.010
        self.start_y_abort = 0.020
        self.start_yaw_warn = math.radians(1.0)
        self.start_yaw_abort = math.radians(2.0)
        self.start_chi_warn = 0.008
        self.start_chi_abort = 0.015
        self.start_speed_warn = 0.36

        # ================================================================
        # 5) A3 smooth terminal phase regularization
        # ================================================================
        # Conditioning indicator rho_chi = chi/R. The original budget field
        # is used for rho_chi >= rho_H. The terminal phase-profile realization
        # is used for rho_chi <= rho_L. Between them a cubic smoothstep blends
        # the two curvature commands. This changes only the off-manifold
        # realization; both controllers coincide on the nominal matched profile.
        self.rho_chi_high = 0.030
        self.rho_chi_low = 0.020
        if not (0.0 < self.rho_chi_low < self.rho_chi_high):
            raise RuntimeError('Require 0 < rho_chi_low < rho_chi_high.')

        # Once full profile mode has been reached, latch it for the remainder
        # of the run. This prevents tiny measurement noise in chi from toggling
        # the implementation back into the ill-conditioned budget realization.
        self.profile_mode_latched = False
        self.regularization_start_time = None
        self.profile_latch_time = None
        self.omega_i = 0.0

        # Final hardware-only heading hold. Once the virtual point enters the
        # last 0.26 m, leave the singular terminal geometry and hold heading.
        # No z condition is used; this avoids missing the handoff when a
        # disturbance leaves a few degrees of bearing error near the target.
        self.terminal_R_switch = 0.26
        self.terminal_heading_gain = 1.0  # rad/s per rad
        self.post_T_timeout = 0.70  # s, only for measuring a late gate crossing

        # LUT range.  It is denser near z=0 through logarithmic spacing.
        self.lut_z_min = math.radians(0.02)
        self.lut_N = 2400
        self.lut = self.build_phase_lut()

        # ================================================================
        # 6) ROS state -- pose-synchronous execution
        # ================================================================
        # Subscriber callbacks may run in separate rospy threads.  Protect the
        # pose packet so x/y/yaw/stamp/seq are always read consistently.
        self.pose_lock = threading.Lock()
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.pose_received = False
        self.pose_seq = 0
        self.last_pose_stamp = None
        self.last_pose_rx_time = None
        self.pose_stamp_source = 'none'

        self.actual_speed = 0.0
        self.actual_yaw_rate = 0.0
        self.yaw_rate_filt = 0.0
        self.yaw_rate_filter_initialized = False
        self.last_odom_rx_time = None
        self.odom_received = False

        # Process each NOKOV pose at most once.  The 50-Hz loop may run faster
        # than the pose stream; stale-loop iterations only re-publish the last
        # command and never advance S(t) or recompute chi.
        self.last_processed_pose_seq = -1
        self.last_processed_pose_stamp = None
        self.prev_processed_pose = None
        self.last_control_vals = {}
        self.last_control_t = -1.0

        self.state = self.STATE_APPROACH
        self.guidance_start_time = None  # interpolated start-line POSE timestamp
        self.last_guidance_elapsed = None
        self.chi_hat = None  # diagnostic only in A3

        # Command memory used when no fresh pose is available.
        self.last_v_cmd = 0.0
        self.last_omega_cmd = 0.0

        # Pose timestamp watchdog.  A normal one-loop stale pose is harmless;
        # only a genuinely old measurement stops the vehicle.
        self.pose_watchdog_s = 0.10

        # Run-level diagnostics.
        self.peak_abs_sigma = 0.0
        self.peak_abs_u_raw = 0.0
        self.peak_abs_u_cmd = 0.0
        self.peak_abs_u_actual_est = 0.0
        self.peak_abs_omega_actuator = 0.0
        self.yaw_servo_sat_count = 0
        self.guidance_control_samples = 0
        self.hard_sat_sample_count = 0
        self.hard_sat_time = 0.0
        self.min_chi_direct = float('inf')
        self.max_abs_chi_gap = 0.0
        self.max_pose_age = 0.0
        self.max_pose_dt = 0.0
        self.stale_loop_count = 0

        # Gate-crossing interpolation uses consecutive FRESH pose samples.
        self.prev_gate_pose = None

        self.terminal_switch_time = None
        self.crossing_reported = False

        # ================================================================
        # 7) Logging
        # ================================================================
        log_dir = os.path.expanduser('~')
        filename = datetime.now().strftime('phase_field_A3_%Y%m%d_%H%M%S.csv')
        self.csv_path = os.path.join(log_dir, filename)
        self.csv_file = open(self.csv_path, 'w')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            'ros_time', 'pose_stamp', 'pose_age', 'pose_dt',
            'fresh_pose', 'pose_seq', 'pose_stamp_source',
            'state', 't_guidance',
            'x_marker', 'y_marker', 'yaw_deg', 'x_kin', 'y_kin', 'kin_offset_m',
            'speed_odom', 'speed_ref', 'speed_cmd',
            'R', 'los_deg', 'sigma_deg', 'z_deg',
            'S_cmd', 'chi_used', 'chi_direct', 'chi_hat', 'chi_hat_minus_direct',
            'rho_chi', 'reg_mu', 'control_mode',
            'kappa', 'gamma', 'q_c', 'qd', 'dqdz',
            'h_budget_deg', 'e_budget_deg', 'u_budget',
            'h_profile_deg', 'e_profile_deg', 'u_profile',
            'h_deg', 'e_sigma_deg',
            'u_raw', 'u_cmd', 'omega_raw', 'omega_cmd',
            'omega_des', 'omega_servo_pre', 'omega_controller',
            'omega_disturbance', 'disturbance_active', 'disturbance_actuator_saturated',
            'omega_odom', 'omega_odom_filt', 'yaw_rate_error',
            'u_actual_est', 'odom_age', 'yaw_servo_active', 'yaw_servo_saturated',
            'omega_integral_term', 'yaw_integrator_active',
            'fov_margin_deg', 'curvature_margin',
            'paper_fov_violation', 'paper_u_violation',
            'hard_saturation_active', 'terminal_hold_active'
        ])
        self.csv_rows_since_flush = 0
        rospy.on_shutdown(self.shutdown_hook)

        # ================================================================
        # 8) ROS I/O -- same interface as the existing TIE experiment code
        # ================================================================
        rospy.Subscriber('/vrpn_client_node/car1/pose', PoseStamped,
                         self.pose_callback, queue_size=1)
        rospy.Subscriber('/car1/odom', Odometry,
                         self.odom_callback, queue_size=1)
        self.cmd_pub = rospy.Publisher('/car1/cmd_vel', Twist, queue_size=10)

        pub_names = [
            'R', 'sigma_deg', 'z_deg', 'chi_used', 'chi_hat', 'chi_direct', 'chi_gap',
            'rho_chi', 'reg_mu', 'q_c', 'qd', 'h_deg', 'e_sigma_deg',
            'u_budget', 'u_profile', 'u_raw', 'u_cmd',
            'omega_cmd', 'omega_des', 'omega_servo_pre', 'omega_controller',
            'omega_disturbance', 'disturbance_active', 'omega_odom', 'omega_odom_filt',
            'yaw_rate_error', 'omega_integral_term', 'u_actual_est',
            'speed_odom', 'speed_ref', 'speed_cmd'
        ]
        self.pubs = {
            name: rospy.Publisher('/phase_field_a3/' + name, Float64, queue_size=10)
            for name in pub_names
        }

        self.rate = rospy.Rate(50)

        rospy.loginfo('===========================================================')
        rospy.loginfo('Motion-budget phase-field hardware experiment A3 initialized')
        rospy.loginfo('Place car near (2.0, -1.5) m, heading about 180 deg.')
        rospy.loginfo('Timing/guidance begin ONLY at decreasing-x crossing x=1.5 m.')
        rospy.loginfo('Physical marker task: (1.5,-1.5,180deg) -> (-1.5,1.5,90deg), T=12 s')
        rospy.loginfo('Virtual kinematic point offset d_eff=%.3f m', self.d_eff)
        rospy.loginfo('Virtual start=(%.3f,%.3f), virtual target=(%.3f,%.3f) m',
                      self.start_kin_x, self.start_kin_y, self.target_kin_x, self.target_kin_y)
        rospy.loginfo('Nominal virtual geometry: R0=%.6f m, z0=%.4f deg, sigma0=%.4f deg',
                      self.R0_nom, math.degrees(self.z0_nom), math.degrees(self.sigma0_nom))
        rospy.loginfo('V_ref=%.3f m/s | calibrated actuator cmd=%.3f m/s',
                      self.V, self.V_cmd_ff)
        rospy.loginfo('sigma_F=55 deg | u_max=%.2f 1/m', self.u_max_paper)
        rospy.loginfo('k_f=%.2f | a*=%.10f | b*=%.10f | expected Psi*=%.4f',
                      self.k_f, self.a_star, self.b_star, self.nominal_psi)
        rospy.loginfo('Controller update: fresh NOKOV poses only; S(t) uses pose timestamp')
        rospy.loginfo('A3 terminal blend: rho_chi=chi/R, budget for >= %.3f, profile for <= %.3f',
                      self.rho_chi_high, self.rho_chi_low)
        rospy.loginfo('A3 hard curvature safety: |u_des| <= %.3f 1/m, hence |omega_des| <= %.3f rad/s; u_raw remains logged',
                      self.u_max_paper, self.omega_hard)
        rospy.loginfo('A3 yaw-rate servo: omega_act = omega_des + %.2f*e_omega + omega_i; actuator limit %.3f rad/s, LPF tau %.3f s',
                      self.k_omega, self.omega_actuator_max, self.yaw_rate_filter_tau)
        rospy.loginfo('A3 bounded terminal integral: Ki=%.3f 1/s, |omega_i|<=%.3f rad/s; active only after PROFILE latch',
                      self.k_i_omega, self.omega_i_max)
        rospy.loginfo('A3 start qualification: |y+1.5|<=%.3f m, |yaw-180|<=%.1f deg, |chi0-chi0_nom|<=%.3f m',
                      self.start_y_abort, math.degrees(self.start_yaw_abort), self.start_chi_abort)
        rospy.loginfo('A3 terminal handoff: R<=%.3f m -> heading hold (distance-only; no z threshold)',
                      self.terminal_R_switch)
        rospy.logwarn('A3 injected disturbance: %+0.3f rad/s added at actuator side for %.2f<=t<%.2f s (duration %.2f s, open-loop impulse %.2f deg)',
                      self.disturb_omega, self.disturb_t0, self.disturb_t1,
                      self.disturb_t1 - self.disturb_t0,
                      math.degrees(self.disturb_omega * (self.disturb_t1 - self.disturb_t0)))
        rospy.loginfo('Exact profile mode is latched once fully entered; tiny negative chi is then logged, not auto-aborted.')
        rospy.loginfo('Pose watchdog: %.3f s', self.pose_watchdog_s)
        rospy.loginfo('CSV: %s', self.csv_path)
        rospy.loginfo('===========================================================')

    # ------------------------------------------------------------------
    # Basic utilities
    # ------------------------------------------------------------------
    @staticmethod
    def sat(x, lo, hi):
        return max(lo, min(hi, x))

    @staticmethod
    def normalize_angle(a):
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def slew_limit(self, x, x_last, rate, dt):
        dx = self.sat(x - x_last, -rate * dt, rate * dt)
        return x_last + dx

    def one_sided_growth_limit(self, target, last, rate, dt):
        """Limit only growth of |omega|; allow immediate motion toward zero.

        If the command reverses sign, the old steering magnitude may collapse
        immediately, while growth in the new direction starts from zero at the
        configured rate.  Returns (limited_value, was_limited).
        """
        dt = max(0.0, float(dt))
        step = max(0.0, float(rate)) * dt
        if abs(target) <= 1e-12:
            return 0.0, False
        if abs(last) <= 1e-12:
            lim = math.copysign(min(abs(target), step), target)
            return lim, abs(lim - target) > 1e-12
        if target * last > 0.0:
            # Same sign: reductions in steering authority are immediate.
            if abs(target) <= abs(last):
                return target, False
            lim_mag = min(abs(target), abs(last) + step)
            lim = math.copysign(lim_mag, target)
            return lim, abs(lim - target) > 1e-12
        # Sign reversal: drop the old magnitude immediately, then allow only
        # rate-limited growth into the opposite steering direction.
        lim = math.copysign(min(abs(target), step), target)
        return lim, abs(lim - target) > 1e-12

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

    def shutdown_hook(self):
        try:
            self.publish_cmd(0.0, 0.0, 0.02, apply_slew=False)
        except Exception:
            pass
        if hasattr(self, 'csv_file') and not self.csv_file.closed:
            self.csv_file.close()
            rospy.loginfo('CSV saved to: %s', self.csv_path)

    # ------------------------------------------------------------------
    # Bernstein template and one-dimensional phase-field LUT
    # ------------------------------------------------------------------
    def bernstein_coefficients(self):
        c = np.zeros(self.n_bern + 1, dtype=float)
        c[0] = 0.0
        c[1] = self.a_f * self.z0_nom / self.n_bern
        c[self.n_bern] = self.q0
        for i in range(2, self.n_bern):
            w_i = -1.0 + 2.0 * float(i - 2) / float(self.n_bern - 3)
            c[i] = self.q0 + self.a_star + self.b_star * w_i
        return c

    @staticmethod
    def cumulative_trapezoid_np(f, x):
        seg = 0.5 * (f[1:] + f[:-1]) * np.diff(x)
        return np.concatenate(([0.0], np.cumsum(seg)))

    def build_phase_lut(self):
        """Reconstruct kappa_d(z) and gamma_d(z)=kappa'/kappa once at startup."""
        n = self.n_bern
        z = np.geomspace(self.lut_z_min, self.z0_nom, self.lut_N)
        x = z / self.z0_nom
        c = self.bernstein_coefficients()

        # Bernstein basis B_i^n and derivative dB_i^n/dx.
        B = np.zeros((n + 1, z.size), dtype=float)
        Bm = np.zeros((n, z.size), dtype=float)
        for i in range(n + 1):
            B[i, :] = math.comb(n, i) * (x ** i) * ((1.0 - x) ** (n - i))
        for i in range(n):
            Bm[i, :] = math.comb(n - 1, i) * (x ** i) * ((1.0 - x) ** (n - 1 - i))

        dBdx = np.zeros_like(B)
        for i in range(n + 1):
            left = Bm[i - 1, :] if i >= 1 else 0.0
            right = Bm[i, :] if i <= n - 1 else 0.0
            dBdx[i, :] = n * (left - right)

        qd = np.dot(c, B)
        dqdz = np.dot(c, dBdx) / self.z0_nom

        if np.any(qd <= 0.0):
            raise RuntimeError('Bernstein template is nonpositive in LUT domain.')
        if np.max(qd) > self.qF + 1e-10:
            raise RuntimeError('Bernstein template violates coefficient-certified FOV.')

        vartheta = (1.0 - qd ** 2) / (2.0 * qd)

        # R_d(z) = R0 * exp( integral_{z0}^{z} vartheta(q_d) dz ).
        int_v = self.cumulative_trapezoid_np(vartheta, z)
        int_z_to_z0 = int_v[-1] - int_v
        Rd = self.R0_nom * np.exp(-int_z_to_z0)

        # chi_d(z) = integral_0^z R_d q_d dz.
        # The small [0,z_min] part is initialized analytically from the terminal
        # asymptotics, which preserves kappa_d -> k_f numerically.
        c_R = Rd[0] / (z[0] ** (self.k_f - 2.0))
        chi_init = (c_R * self.a_f / self.k_f) * (z[0] ** self.k_f)
        chi_d = chi_init + self.cumulative_trapezoid_np(Rd * qd, z)

        kappa = z * Rd * qd / chi_d
        gamma = (1.0 / z + vartheta + dqdz / qd - Rd * qd / chi_d)

        # Nominal curvature for a startup self-check.
        u_nom = (-4.0 * self.s_branch * qd * dqdz /
                 (Rd * (1.0 + qd ** 2) ** 2)
                 - 2.0 * self.s_branch * qd /
                 (Rd * (1.0 + qd ** 2)))
        sigma_nom = 2.0 * self.s_branch * np.arctan(qd)

        # A3 consistency check: the terminal phase-profile realization must
        # reproduce exactly the same nominal curvature on the matched profile.
        u_profile_nom = (
            -2.0 * dqdz * np.sin(sigma_nom) / (Rd * (1.0 + qd ** 2))
            - np.sin(sigma_nom) / Rd
        )
        profile_equiv_err = float(np.max(np.abs(u_profile_nom - u_nom)))

        budget_residual = chi_d[-1] - self.chi0_nom
        peak_u = float(np.max(np.abs(u_nom)))
        peak_sigma = float(np.max(np.abs(sigma_nom)))

        if abs(budget_residual) > 2e-4:
            raise RuntimeError('A1 LUT budget mismatch: %.6g m' % budget_residual)
        if peak_u > self.u_max_paper + 5e-4:
            raise RuntimeError('A1 nominal curvature exceeds paper limit.')
        if peak_sigma > self.sigma_F + math.radians(0.05):
            raise RuntimeError('A1 nominal FOV exceeds paper limit.')
        if profile_equiv_err > 1e-9:
            raise RuntimeError('A3 profile realization does not match nominal curvature.')

        rospy.loginfo('A3 LUT check: chi_d(z0)=%.6f m (target %.6f, residual %.3e)',
                      chi_d[-1], self.chi0_nom, budget_residual)
        rospy.loginfo('A3 LUT check: max|sigma_d|=%.4f deg, max|u_d|=%.6f 1/m',
                      math.degrees(peak_sigma), peak_u)
        rospy.loginfo('A3 LUT check: kappa(z0)=%.6f, kappa terminal approx=%.6f',
                      kappa[-1], kappa[0])
        rospy.loginfo('A3 LUT check: max |u_profile_nom-u_nom| = %.3e 1/m',
                      profile_equiv_err)

        return {
            'z': z,
            'kappa': kappa,
            'gamma': gamma,
            'qd': qd,
            'Rd': Rd,
            'chi_d': chi_d,
            'dqdz': dqdz,
            'u_nom': u_nom,
            'sigma_nom': sigma_nom,
        }

    def lookup_gain(self, z):
        if z < self.lut_z_min:
            zq = self.lut_z_min
        elif z > self.z0_nom:
            zq = self.z0_nom
        else:
            zq = z
        kappa = float(np.interp(zq, self.lut['z'], self.lut['kappa']))
        gamma = float(np.interp(zq, self.lut['z'], self.lut['gamma']))
        return kappa, gamma

    def lookup_phase_profile(self, z):
        """Return q_d(z), q_d'(z) for the A3 terminal phase realization.

        Below the LUT minimum, use the analytic terminal expansion
        q_d(z)=a_f*z+O(z^2), q_d'(z)=a_f+O(z). This avoids freezing q_d at
        a nonzero value when z becomes very small.
        """
        if z <= 0.0:
            return 0.0, self.a_f
        if z < self.lut_z_min:
            return self.a_f * z, self.a_f
        zq = min(z, self.z0_nom)
        qd = float(np.interp(zq, self.lut['z'], self.lut['qd']))
        dqdz = float(np.interp(zq, self.lut['z'], self.lut['dqdz']))
        return qd, dqdz

    # ------------------------------------------------------------------
    # Geometry and controller
    # ------------------------------------------------------------------
    def kinematic_point_from_marker(self, x_marker, y_marker, yaw):
        """Map raw NOKOV marker pose to the calibrated virtual kinematic point."""
        x_kin = x_marker - self.d_eff * math.cos(yaw)
        y_kin = y_marker - self.d_eff * math.sin(yaw)
        return x_kin, y_kin

    def current_geometry(self):
        return self.geometry_from_pose(self.current_x, self.current_y, self.current_yaw)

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

    def feedback_control(self, R, z, chi, sigma):
        if R <= 0.0 or z <= 0.0 or chi <= 0.0:
            raise ValueError('phase-field domain requires R,z,chi > 0')

        kappa, gamma = self.lookup_gain(z)
        q_c = kappa * chi / (R * z)
        if not math.isfinite(q_c) or q_c <= 0.0:
            raise ValueError('nonpositive/nonfinite q_c')

        h = 2.0 * self.s_branch * math.atan(q_c)
        e_sigma = self.normalize_angle(sigma - h)

        factor = 2.0 * self.s_branch * q_c / (1.0 + q_c * q_c)
        F0 = -math.cos(sigma)
        F1 = -self.s_branch * math.sin(sigma) / R
        F2 = -(1.0 - math.cos(sigma))

        DhF = factor * (
            (-1.0 / R) * F0
            + (gamma - 1.0 / z) * F1
            + (1.0 / chi) * F2
        )

        v_sigma = -self.k_sigma * e_sigma
        u_raw = DhF - math.sin(sigma) / R + v_sigma
        u_cmd = self.sat(u_raw, -self.u_hard, self.u_hard)

        return {
            'kappa': kappa,
            'gamma': gamma,
            'q_c': q_c,
            'h': h,
            'e_sigma': e_sigma,
            'u_raw': u_raw,
            'u_cmd': u_cmd,
            'hard_sat': abs(u_cmd - u_raw) > 1e-10,
        }

    def terminal_profile_control(self, R, z, sigma):
        """Numerically well-conditioned terminal realization of the same
        nominal phase profile. It contains no 1/chi term.
        """
        if R <= 0.0 or z <= 0.0:
            raise ValueError('terminal profile controller requires R,z > 0')

        qd, dqdz = self.lookup_phase_profile(z)
        if qd < 0.0 or not math.isfinite(qd) or not math.isfinite(dqdz):
            raise ValueError('invalid q_d or q_d derivative')

        h_profile = 2.0 * self.s_branch * math.atan(qd)
        e_profile = self.normalize_angle(sigma - h_profile)

        # dh_d/dell = -2*q_d'(z)*sin(sigma)/(R*(1+q_d^2)).
        # u = dh_d/dell - sin(sigma)/R - k_sigma*(sigma-h_d).
        u_profile = (
            -2.0 * dqdz * math.sin(sigma) / (R * (1.0 + qd * qd))
            - math.sin(sigma) / R
            - self.k_sigma * e_profile
        )

        return {
            'qd': qd,
            'dqdz': dqdz,
            'h_profile': h_profile,
            'e_profile': e_profile,
            'u_profile': u_profile,
        }

    def v15_control(self, R, z, chi, sigma, t):
        """A3 smooth blend between budget and terminal profile realizations.

        The original budget realization is active for chi/R >= rho_chi_high.
        The profile realization is active for chi/R <= rho_chi_low. After the
        profile mode is reached once, it is latched for the rest of the run.
        """
        if R <= 0.0 or z <= 0.0:
            raise ValueError('A3 controller requires R,z > 0')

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
                            'A3 PROFILE mode FORCE-LATCHED at t=%.3f s after chi crossed zero: '
                            'rho_chi=%.5f, chi=%+.5f m, R=%.3f m',
                            t, rho_chi, chi, R)
                else:
                    raise ValueError('chi <= 0 before entering A3 regularization band')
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
                        'A3 terminal regularization START at t=%.3f s: '
                        'rho_chi=%.5f, chi=%.4f m, R=%.3f m',
                        t, rho_chi, chi, R)

                if mu >= 1.0 - 1e-12:
                    self.profile_mode_latched = True
                    if self.profile_latch_time is None:
                        self.profile_latch_time = t
                        rospy.logwarn(
                            'A3 terminal PROFILE mode LATCHED at t=%.3f s: '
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

    def approach_controller(self, y, yaw):
        y_err = y - self.approach_y_ref
        theta_ref = self.normalize_angle(
            self.approach_heading_ref + self.approach_line_gain * y_err)
        yaw_err = self.normalize_angle(theta_ref - yaw)
        omega = self.approach_heading_gain * yaw_err
        omega = self.sat(omega, -self.approach_omega_max, self.approach_omega_max)
        return self.V_cmd_ff, omega

    def terminal_heading_controller(self, yaw):
        yaw_err = self.normalize_angle(self.theta_f - yaw)
        omega = self.terminal_heading_gain * yaw_err
        omega = self.sat(omega, -self.omega_hard, self.omega_hard)
        return self.V_cmd_ff, omega

    # ------------------------------------------------------------------
    # Command, telemetry, and start/crossing logic
    # ------------------------------------------------------------------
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

    def yaw_rate_servo(self, v, omega_des, dt, t_guidance=None):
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

        # --------------------------------------------------------------
        # A3 actuator-side transient disturbance.  This is intentionally
        # outside the theoretical/high-level curvature command: the nominal
        # yaw-rate controller first computes omega_limited, then a known bias
        # is injected for a short, repeatable time window.
        # --------------------------------------------------------------
        disturbance_active = bool(
            self.state == self.STATE_GUIDANCE and
            t_guidance is not None and math.isfinite(t_guidance) and
            self.disturb_t0 <= t_guidance < self.disturb_t1
        )
        omega_disturbance = self.disturb_omega if disturbance_active else 0.0
        omega_controller = omega_limited

        if disturbance_active:
            self.disturbance_active_count += 1
            self.peak_abs_omega_disturbance = max(
                self.peak_abs_omega_disturbance, abs(omega_disturbance))
            if not self.disturbance_started_logged:
                rospy.logwarn('A3 DISTURBANCE START at t=%.3f s: omega_controller=%+.4f, injected=%+.4f rad/s',
                              t_guidance, omega_controller, omega_disturbance)
                self.disturbance_started_logged = True
        elif (self.disturbance_started_logged and
              not self.disturbance_ended_logged and
              t_guidance is not None and math.isfinite(t_guidance) and
              t_guidance >= self.disturb_t1):
            rospy.logwarn('A3 DISTURBANCE END at t=%.3f s: injected yaw-rate bias removed; autonomous recovery begins',
                          t_guidance)
            self.disturbance_ended_logged = True

        omega_with_disturbance = omega_controller + omega_disturbance
        omega_after_disturbance = self.sat(omega_with_disturbance,
                                           -self.omega_actuator_max,
                                           self.omega_actuator_max)
        disturbance_actuator_saturated = (
            abs(omega_after_disturbance - omega_with_disturbance) > 1e-10
        )
        if disturbance_actuator_saturated:
            self.disturbance_actuator_sat_count += 1

        # Keep the A3 low-level stack otherwise unchanged.
        omega_cmd = self.publish_cmd(v, omega_after_disturbance, dt, apply_slew=False)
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
            'omega_controller': omega_controller,
            'omega_disturbance': omega_disturbance,
            'disturbance_active': disturbance_active,
            'disturbance_actuator_saturated': disturbance_actuator_saturated,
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

    def start_line_crossing(self, prev_pose, pose):
        """Return interpolated x=1.5 crossing using consecutive FRESH poses."""
        if prev_pose is None:
            return None
        if not (prev_pose['x'] > self.start_x and pose['x'] <= self.start_x):
            return None

        dx = pose['x'] - prev_pose['x']
        alpha = 1.0 if abs(dx) < 1e-12 else (self.start_x - prev_pose['x']) / dx
        alpha = self.sat(alpha, 0.0, 1.0)

        t0 = prev_pose['stamp'].to_sec()
        t1 = pose['stamp'].to_sec()
        tc = t0 + alpha * (t1 - t0)
        yc = prev_pose['y'] + alpha * (pose['y'] - prev_pose['y'])
        dyaw = self.normalize_angle(pose['yaw'] - prev_pose['yaw'])
        yawc = self.normalize_angle(prev_pose['yaw'] + alpha * dyaw)

        return {
            'time': rospy.Time.from_sec(tc),
            'x': self.start_x,
            'y': yc,
            'yaw': yawc,
            'alpha': alpha,
        }

    def activate_guidance(self, pose, crossing):
        # Use the interpolated start-line state for timing and initial-condition
        # diagnostics.  The feedback itself starts at the current measured state
        # immediately after the crossing is detected.
        x0 = crossing['x']
        y0 = crossing['y']
        yaw0 = crossing['yaw']
        R, los, sigma, z = self.geometry_from_pose(x0, y0, yaw0)
        y_err = y0 - self.start_y
        yaw_err = self.normalize_angle(yaw0 - self.theta_0_nom)

        chi0_candidate = self.S0 - R
        chi0_err = chi0_candidate - self.chi0_nom
        if (abs(y_err) > self.start_y_abort or
                abs(yaw_err) > self.start_yaw_abort or
                abs(chi0_err) > self.start_chi_abort):
            rospy.logerr('START-LINE ABORT: y error=%+.3f m, yaw error=%+.2f deg, chi0 error=%+.4f m',
                         y_err, math.degrees(yaw_err), chi0_err)
            self.state = self.STATE_ABORT
            return False

        if (abs(y_err) > self.start_y_warn or
                abs(yaw_err) > self.start_yaw_warn or
                abs(chi0_err) > self.start_chi_warn):
            rospy.logwarn('Start-line mismatch: y error=%+.3f m, yaw error=%+.2f deg, chi0 error=%+.4f m',
                          y_err, math.degrees(yaw_err), chi0_err)
        if self.odom_received and self.actual_speed < self.start_speed_warn:
            rospy.logwarn('Start-line odom speed is low: %.3f m/s (paper target %.3f)',
                          self.actual_speed, self.V)

        if z <= 0.0 or z > self.z0_nom + math.radians(0.8):
            rospy.logerr('START-LINE ABORT: z=%.3f deg outside intended branch/domain',
                         math.degrees(z))
            self.state = self.STATE_ABORT
            return False

        self.guidance_start_time = crossing['time']
        self.last_guidance_elapsed = 0.0
        self.chi_hat = self.S0 - R
        self.profile_mode_latched = False
        self.regularization_start_time = None
        self.profile_latch_time = None
        self.omega_i = 0.0
        if self.chi_hat <= 0.0:
            rospy.logerr('START-LINE ABORT: chi0=%.6f <= 0', self.chi_hat)
            self.state = self.STATE_ABORT
            return False

        self.state = self.STATE_GUIDANCE
        self.prev_gate_pose = {
            'x': crossing['x'], 'y': crossing['y'], 'yaw': crossing['yaw'],
            'stamp': crossing['time'], 't': 0.0
        }

        # Evaluate actual initial phase mismatch for diagnostic purposes.
        try:
            fb = self.feedback_control(R, max(z, self.lut_z_min), self.S0 - R, sigma)
            e0 = math.degrees(fb['e_sigma'])
        except Exception:
            e0 = float('nan')

        rospy.loginfo('================ A3 GUIDANCE ACTIVATED ================')
        xk0, yk0 = self.kinematic_point_from_marker(x0, y0, yaw0)
        rospy.loginfo('interpolated marker start pose: (%.4f, %.4f) m, yaw=%.3f deg',
                      x0, y0, math.degrees(yaw0))
        rospy.loginfo('virtual kinematic start point: (%.4f, %.4f) m', xk0, yk0)
        rospy.loginfo('controller activation delay after crossing = %.4f s',
                      max(0.0, (pose['stamp'] - self.guidance_start_time).to_sec()))
        rospy.loginfo('R0=%.6f m, z0=%.4f deg, sigma0=%.4f deg',
                      R, math.degrees(z), math.degrees(sigma))
        rospy.loginfo('S0=%.6f m, chi0=%.6f m, e_sigma0=%.4f deg',
                      self.S0, self.chi_hat, e0)
        rospy.loginfo('paper speed V_ref=%.3f m/s | actuator linear cmd=%.3f m/s',
                      self.V, self.V_cmd_ff)
        rospy.loginfo('timer reset to t=0 at x=1.5 crossing')
        rospy.loginfo('=======================================================')
        return True

    def check_gate_crossing(self, pose, t_now):
        """Interpolate first y=target_y crossing using fresh pose samples."""
        if self.prev_gate_pose is None:
            self.prev_gate_pose = {
                'x': pose['x'], 'y': pose['y'], 'yaw': pose['yaw'],
                'stamp': pose['stamp'], 't': t_now
            }
            return False

        prev = self.prev_gate_pose
        crossed = prev['y'] < self.target_y <= pose['y']
        if not crossed:
            self.prev_gate_pose = {
                'x': pose['x'], 'y': pose['y'], 'yaw': pose['yaw'],
                'stamp': pose['stamp'], 't': t_now
            }
            return False

        dy = pose['y'] - prev['y']
        alpha = 1.0 if abs(dy) < 1e-12 else (self.target_y - prev['y']) / dy
        alpha = self.sat(alpha, 0.0, 1.0)

        t_cross = prev['t'] + alpha * (t_now - prev['t'])
        x_cross = prev['x'] + alpha * (pose['x'] - prev['x'])
        dyaw = self.normalize_angle(pose['yaw'] - prev['yaw'])
        yaw_cross = self.normalize_angle(prev['yaw'] + alpha * dyaw)

        time_err = t_cross - self.T
        x_err = x_cross - self.target_x
        heading_err = self.normalize_angle(yaw_cross - self.theta_f)
        xk_cross, yk_cross = self.kinematic_point_from_marker(
            x_cross, self.target_y, yaw_cross)
        kin_terminal_err = math.hypot(
            xk_cross - self.target_kin_x, yk_cross - self.target_kin_y)

        rospy.loginfo('================ GATE CROSSING ========================')
        rospy.loginfo('t_cross = %.4f s | timing error = %+.4f s', t_cross, time_err)
        rospy.loginfo('x_cross = %.4f m | lateral error = %+.4f m', x_cross, x_err)
        rospy.loginfo('heading_cross = %.3f deg | heading error = %+.3f deg',
                      math.degrees(yaw_cross), math.degrees(heading_err))
        rospy.loginfo('virtual-point terminal error at marker crossing = %.4f m',
                      kin_terminal_err)
        if self.regularization_start_time is not None:
            rospy.loginfo('A3 regularization started at t=%.4f s',
                          self.regularization_start_time)
        if self.profile_latch_time is not None:
            rospy.loginfo('A3 profile mode latched at t=%.4f s',
                          self.profile_latch_time)
        if self.terminal_switch_time is not None:
            rospy.loginfo('final tiny terminal hold activated at t=%.4f s',
                          self.terminal_switch_time)
        rospy.loginfo('run max |sigma| = %.3f deg (limit 55 deg)',
                      math.degrees(self.peak_abs_sigma))
        rospy.loginfo('run max |u_raw| = %.5f 1/m (paper limit %.3f)',
                      self.peak_abs_u_raw, self.u_max_paper)
        rospy.loginfo('run max |u_cmd| = %.5f 1/m (desired curvature after paper limiter %.3f)',
                      self.peak_abs_u_cmd, self.u_max_paper)
        rospy.loginfo('run max |u_actual_est| = %.5f 1/m from filtered odom yaw-rate',
                      self.peak_abs_u_actual_est)
        rospy.loginfo('run max |omega_actuator| = %.5f rad/s (actuator limit %.3f) | yaw-servo saturation samples=%d',
                      self.peak_abs_omega_actuator, self.omega_actuator_max,
                      self.yaw_servo_sat_count)
        rospy.loginfo('A3 yaw integral: peak |omega_i|=%.5f rad/s (limit %.3f) | active samples=%d | clamp samples=%d',
                      self.peak_abs_omega_i, self.omega_i_max,
                      self.yaw_integrator_active_count, self.yaw_integrator_clamp_count)
        rospy.loginfo('A3 disturbance: commanded window [%.2f, %.2f) s, bias=%+.3f rad/s | active samples=%d | disturbance-side actuator saturation=%d',
                      self.disturb_t0, self.disturb_t1, self.disturb_omega,
                      self.disturbance_active_count, self.disturbance_actuator_sat_count)
        sat_fraction = (float(self.hard_sat_sample_count) / self.guidance_control_samples
                        if self.guidance_control_samples > 0 else 0.0)
        rospy.loginfo('A3 hard-saturation samples = %d/%d (%.2f%%), approx duration = %.4f s',
                      self.hard_sat_sample_count, self.guidance_control_samples,
                      100.0 * sat_fraction, self.hard_sat_time)
        rospy.loginfo('min chi_direct = %.6f m | max |chi_hat-chi_direct| = %.6f m',
                      self.min_chi_direct, self.max_abs_chi_gap)
        rospy.loginfo('max pose age = %.4f s | max fresh-pose dt = %.4f s | stale loops = %d',
                      self.max_pose_age, self.max_pose_dt, self.stale_loop_count)
        rospy.loginfo('=======================================================')

        self.crossing_reported = True
        self.state = self.STATE_DONE
        return True

    def write_csv(self, now, pose, state_name, t_guidance, vals,
                  fresh_pose, pose_dt):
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
            vals.get('omega_controller', float('nan')),
            vals.get('omega_disturbance', 0.0),
            int(vals.get('disturbance_active', False)),
            int(vals.get('disturbance_actuator_saturated', False)),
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
        self.csv_writer.writerow(row)
        self.csv_rows_since_flush += 1
        if self.csv_rows_since_flush >= 25:
            self.csv_file.flush()
            self.csv_rows_since_flush = 0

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

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        rospy.loginfo('Waiting for NOKOV pose...')
        try:
            msg = rospy.wait_for_message('/vrpn_client_node/car1/pose',
                                         PoseStamped, timeout=8.0)
            # The subscriber may already have received a pose; feeding this
            # message explicitly is harmless because pose_seq makes each stored
            # packet a well-defined sample for the main loop.
            self.pose_callback(msg)
        except rospy.ROSException:
            rospy.logerr('No mocap pose received. Node exits.')
            return

        pose0 = self.snapshot_pose()
        if pose0 is None:
            rospy.logerr('Pose snapshot unavailable after wait_for_message.')
            return
        if pose0['x'] <= self.start_x:
            rospy.logerr('Initial x=%.3f is not above start line x=1.5. '
                         'Place the car near x=2.0 and restart.', pose0['x'])
            return

        rospy.loginfo('Approach mode active. Guidance timer has NOT started.')
        rospy.loginfo('Low-level linear cmd %.3f m/s is calibrated for %.3f m/s ground speed.',
                      self.V_cmd_ff, self.V)
        rospy.loginfo('A3 synchronization: controller state advances ONLY on fresh NOKOV poses.')

        last_loop_time = None

        while not rospy.is_shutdown():
            now = rospy.Time.now()
            if last_loop_time is None:
                dt_loop = 0.02
            else:
                dt_loop = (now - last_loop_time).to_sec()
                if dt_loop <= 0.001 or dt_loop > 0.20:
                    dt_loop = 0.02
            last_loop_time = now

            pose = self.snapshot_pose()
            if pose is None or pose['stamp'] is None:
                self.publish_cmd(0.0, 0.0, dt_loop, apply_slew=False)
                rospy.logerr_throttle(0.5, 'No valid NOKOV pose; stopping vehicle.')
                self.state = self.STATE_ABORT
                break

            pose_age = (now - pose['stamp']).to_sec()
            if pose_age < -0.05:
                rospy.logerr('Pose timestamp is %.3f s in the future; stopping.', -pose_age)
                self.publish_cmd(0.0, 0.0, dt_loop, apply_slew=False)
                self.state = self.STATE_ABORT
                break
            pose_age = max(0.0, pose_age)
            self.max_pose_age = max(self.max_pose_age, pose_age)

            # A single 20-ms loop with no new pose is NOT an error.  Only stop
            # when the actual measurement itself has become stale for >0.10 s.
            if pose_age > self.pose_watchdog_s:
                rospy.logerr_throttle(0.2,
                    'NOKOV pose stale for %.3f s (> %.3f s); stopping vehicle.',
                    pose_age, self.pose_watchdog_s)
                self.publish_cmd(0.0, 0.0, dt_loop, apply_slew=False)
                self.state = self.STATE_ABORT
                break

            fresh_pose = (pose['seq'] != self.last_processed_pose_seq)

            if not fresh_pose:
                # Critical V3 behavior: do NOT advance t, S, chi_hat, q_c, h,
                # or u on a stale pose.  Merely keep the previous actuator
                # command alive and record that this loop had no new data.
                self.republish_last_cmd()
                self.log_hold_row(now, pose, float('nan'))
                self.rate.sleep()
                continue

            # Fresh-pose timing.
            if self.last_processed_pose_stamp is None:
                pose_dt = float('nan')
                dt_cmd = 0.02
            else:
                pose_dt = (pose['stamp'] - self.last_processed_pose_stamp).to_sec()
                if pose_dt > 0.0:
                    self.max_pose_dt = max(self.max_pose_dt, pose_dt)
                dt_cmd = pose_dt if 0.001 <= pose_dt <= 0.20 else 0.02
                if pose_dt <= 0.0:
                    rospy.logwarn_throttle(1.0,
                        'Non-increasing fresh pose timestamp dt=%.6f s; using 0.02 s for slew only.',
                        pose_dt)

            self.last_processed_pose_seq = pose['seq']
            self.last_processed_pose_stamp = pose['stamp']

            # ----------------------------------------------------------
            # APPROACH: detect the start line using two fresh pose samples.
            # ----------------------------------------------------------
            if self.state == self.STATE_APPROACH:
                crossing = self.start_line_crossing(self.prev_processed_pose, pose)
                if crossing is not None:
                    if not self.activate_guidance(pose, crossing):
                        self.publish_cmd(0.0, 0.0, dt_cmd, apply_slew=False)
                    # If activation succeeds, fall through and evaluate the
                    # paper controller immediately at THIS fresh pose using
                    # t = pose_stamp - interpolated crossing_stamp.
                else:
                    v_cmd, omega = self.approach_controller(pose['y'], pose['yaw'])
                    omega_cmd = self.publish_cmd(v_cmd, omega, dt_cmd)
                    R, los, sigma, z = self.geometry_from_pose(
                        pose['x'], pose['y'], pose['yaw'])
                    vals = {
                        'speed_ref': self.V, 'speed_cmd': v_cmd, 'R': R, 'los': los,
                        'sigma': sigma, 'z': z, 'omega_raw': omega,
                        'omega_cmd': omega_cmd,
                    }
                    self.last_control_vals = dict(vals)
                    self.last_control_t = -1.0
                    self.write_csv(now, pose, 'APPROACH', -1.0, vals, True, pose_dt)

            # ----------------------------------------------------------
            # GUIDANCE: ALL states and S(t) refer to the same pose stamp.
            # ----------------------------------------------------------
            if self.state == self.STATE_GUIDANCE:
                t = max(0.0, (pose['stamp'] - self.guidance_start_time).to_sec())
                R, los, sigma, z = self.geometry_from_pose(
                    pose['x'], pose['y'], pose['yaw'])

                S_cmd = max(self.V * (self.T - t), 0.0)
                chi_direct = S_cmd - R
                chi_used = chi_direct

                # Diagnostic model surplus, integrated only on fresh poses and
                # using the same pose-synchronous elapsed time.
                if self.last_guidance_elapsed is None:
                    dtg = 0.0
                else:
                    dtg = max(0.0, t - self.last_guidance_elapsed)
                self.last_guidance_elapsed = t
                if dtg > 0.0 and self.chi_hat is not None:
                    self.chi_hat += -self.V * (1.0 - math.cos(sigma)) * dtg
                chi_gap = (self.chi_hat - chi_direct) if self.chi_hat is not None else float('nan')

                self.min_chi_direct = min(self.min_chi_direct, chi_direct)
                if math.isfinite(chi_gap):
                    self.max_abs_chi_gap = max(self.max_abs_chi_gap, abs(chi_gap))

                # First gate crossing always has priority.
                if self.check_gate_crossing(pose, t):
                    self.publish_cmd(0.0, 0.0, dt_cmd, apply_slew=False)

                elif R <= self.terminal_R_switch:
                    self.state = self.STATE_TERMINAL_HOLD
                    self.terminal_switch_time = t
                    rospy.logwarn('A3 terminal handoff / heading hold at t=%.3f s: '
                                  'R=%.3f m, z=%.4f deg, chi_direct=%.3e, profile_latched=%s',
                                  t, R, math.degrees(z), chi_direct,
                                  str(self.profile_mode_latched))

                elif t >= self.T:
                    self.state = self.STATE_POST_T
                    rospy.logwarn('Reached T without gate crossing; entering post-T measurement mode.')

                elif z <= 0.0:
                    rospy.logerr('Bearing branch lost at synchronized pose time: '
                                 't=%.4f, R=%.4f m, z=%.5f deg, chi=%.6g m',
                                 t, R, math.degrees(z), chi_direct)
                    vals = {
                        'speed_ref': self.V, 'speed_cmd': self.V_cmd_ff,
                        'R': R, 'los': los, 'sigma': sigma, 'z': z,
                        'S_cmd': S_cmd, 'chi_used': chi_used,
                        'chi_direct': chi_direct, 'chi_hat': self.chi_hat,
                        'chi_gap': chi_gap,
                        'rho_chi': (chi_direct / R if R > 0.0 else float('nan')),
                        'control_mode': 'BRANCH_ABORT',
                    }
                    self.last_control_vals = dict(vals)
                    self.last_control_t = t
                    self.write_csv(now, pose, 'BRANCH_ABORT', t, vals, True, pose_dt)
                    self.state = self.STATE_ABORT

                elif chi_direct <= 0.0 and self.regularization_start_time is None:
                    # Before the A3 regularization band has been entered, chi<=0
                    # is still a genuine loss of the motion-budget field domain.
                    rospy.logerr('Budget domain lost BEFORE A3 regularization: '
                                 't=%.4f, R=%.4f m, z=%.5f deg, S=%.4f m, '
                                 'chi_direct=%.6g m, chi_hat=%.6g m',
                                 t, R, math.degrees(z), S_cmd, chi_direct,
                                 self.chi_hat if self.chi_hat is not None else float('nan'))
                    vals = {
                        'speed_ref': self.V, 'speed_cmd': self.V_cmd_ff,
                        'R': R, 'los': los, 'sigma': sigma, 'z': z,
                        'S_cmd': S_cmd, 'chi_used': chi_used,
                        'chi_direct': chi_direct, 'chi_hat': self.chi_hat,
                        'chi_gap': chi_gap,
                        'rho_chi': (chi_direct / R if R > 0.0 else float('nan')),
                        'control_mode': 'BUDGET_DOMAIN_ABORT',
                    }
                    self.last_control_vals = dict(vals)
                    self.last_control_t = t
                    self.write_csv(now, pose, 'DOMAIN_ABORT', t, vals, True, pose_dt)
                    self.state = self.STATE_ABORT

                else:
                    if math.isfinite(chi_gap) and abs(chi_gap) > 0.02:
                        rospy.logwarn_throttle(0.5,
                            'Budget-model mismatch: chi_hat-chi_direct=%+.4f m', chi_gap)
                    if chi_direct < 0.02:
                        rospy.logwarn_throttle(0.5,
                            'Small synchronized surplus: chi=S-R=%.4f m (R=%.3f, z=%.2f deg)',
                            chi_direct, R, math.degrees(z))
                    if self.profile_mode_latched and chi_direct <= 0.0:
                        rospy.logwarn_throttle(0.5,
                            'A3 PROFILE mode continues with small negative measured chi=%.4f m; '
                            'timing performance will be judged by gate crossing.', chi_direct)

                    if z > self.z0_nom + math.radians(0.8):
                        rospy.logerr('z=%.3f deg left A3 LUT domain above z0.', math.degrees(z))
                        self.state = self.STATE_ABORT
                    else:
                        try:
                            fb = self.v15_control(R, z, chi_used, sigma, t)
                        except Exception as exc:
                            rospy.logerr('A3 feedback evaluation failed: %s', str(exc))
                            self.state = self.STATE_ABORT
                            fb = None

                        if fb is not None:
                            u_raw = fb['u_raw']
                            u_cmd = fb['u_cmd']
                            # 0.414 is an actuator feedforward command; the
                            # physical/kinematic speed represented in omega=v*u
                            # remains V_ref=0.400 m/s.
                            omega_raw = self.V * u_cmd
                            servo = self.yaw_rate_servo(self.V_cmd_ff, omega_raw, dt_cmd, t_guidance=t)
                            omega_cmd = servo['omega_cmd']

                            fov_margin_deg = math.degrees(self.sigma_F - abs(sigma))
                            curv_margin = self.u_max_paper - abs(u_raw)
                            paper_fov_violation = abs(sigma) > self.sigma_F
                            paper_u_violation = abs(u_raw) > self.u_max_paper

                            self.peak_abs_sigma = max(self.peak_abs_sigma, abs(sigma))
                            self.peak_abs_u_raw = max(self.peak_abs_u_raw, abs(u_raw))
                            self.peak_abs_u_cmd = max(self.peak_abs_u_cmd, abs(u_cmd))
                            self.guidance_control_samples += 1
                            if (math.isfinite(servo['u_actual_est']) and
                                    abs(servo['u_actual_est']) > self.u_max_paper):
                                rospy.logwarn_throttle(0.20,
                                    'Measured yaw-rate implies |u_actual_est|=%.4f > %.3f 1/m; omega_des=%+.4f, actuator=%+.4f',
                                    abs(servo['u_actual_est']), self.u_max_paper,
                                    servo['omega_des'], servo['omega_cmd'])
                            if fb['hard_sat']:
                                self.hard_sat_sample_count += 1
                                if math.isfinite(pose_dt) and pose_dt > 0.0:
                                    self.hard_sat_time += pose_dt

                            if fb['reg_mu'] > 0.0:
                                rospy.loginfo_throttle(0.5,
                                    'A3 %s: rho_chi=%.5f, mu=%.3f, u_budget=%+.4f, '
                                    'u_profile=%+.4f, u=%+.4f',
                                    fb['control_mode'], fb['rho_chi'], fb['reg_mu'],
                                    fb['u_budget'], fb['u_profile'], u_raw)

                            if paper_fov_violation:
                                rospy.logwarn_throttle(0.2,
                                    'PAPER FOV VIOLATION: |sigma|=%.2f deg > 55 deg',
                                    abs(math.degrees(sigma)))
                            if paper_u_violation:
                                rospy.logwarn_throttle(0.2,
                                    'PAPER CURVATURE VIOLATION after A3 regularization: '
                                    '|u_raw|=%.4f > 0.5 1/m [mode=%s, mu=%.3f]',
                                    abs(u_raw), fb['control_mode'], fb['reg_mu'])
                            if fb['hard_sat']:
                                rospy.logwarn_throttle(0.2,
                                    'A3 HARD PAPER-LIMIT saturation active: raw %.4f -> cmd %.4f',
                                    u_raw, u_cmd)

                            vals = {
                                'speed_ref': self.V,
                                'speed_cmd': self.V_cmd_ff,
                                'R': R, 'los': los, 'sigma': sigma, 'z': z,
                                'S_cmd': S_cmd,
                                'chi_used': chi_used,
                                'chi_direct': chi_direct,
                                'chi_hat': self.chi_hat,
                                'chi_gap': chi_gap,
                                'rho_chi': fb['rho_chi'],
                                'reg_mu': fb['reg_mu'],
                                'control_mode': fb['control_mode'],
                                'kappa': fb['kappa'],
                                'gamma': fb['gamma'],
                                'q_c': fb['q_c'],
                                'qd': fb['qd'],
                                'dqdz': fb['dqdz'],
                                'h_budget': fb['h_budget'],
                                'e_budget': fb['e_budget'],
                                'u_budget': fb['u_budget'],
                                'h_profile': fb['h_profile'],
                                'e_profile': fb['e_profile'],
                                'u_profile': fb['u_profile'],
                                'h': fb['h'],
                                'e_sigma': fb['e_sigma'],
                                'u_raw': u_raw,
                                'u_cmd': u_cmd,
                                'omega_raw': omega_raw,
                                'omega_cmd': omega_cmd,
                                'omega_des': servo['omega_des'],
                                'omega_servo_pre': servo['omega_servo_pre'],
                                'omega_controller': servo['omega_controller'],
                                'omega_disturbance': servo['omega_disturbance'],
                                'disturbance_active': servo['disturbance_active'],
                                'disturbance_actuator_saturated': servo['disturbance_actuator_saturated'],
                                'omega_odom': servo['omega_odom'],
                                'omega_odom_filt': servo['omega_odom_filt'],
                                'yaw_rate_error': servo['yaw_rate_error'],
                                'omega_integral_term': servo['omega_integral_term'],
                                'yaw_integrator_active': servo['yaw_integrator_active'],
                                'u_actual_est': servo['u_actual_est'],
                                'odom_age': servo['odom_age'],
                                'yaw_servo_active': servo['yaw_servo_active'],
                                'yaw_servo_saturated': servo['yaw_servo_saturated'],
                                'fov_margin_deg': fov_margin_deg,
                                'curvature_margin': curv_margin,
                                'paper_fov_violation': paper_fov_violation,
                                'paper_u_violation': paper_u_violation,
                                'hard_sat': fb['hard_sat'],
                                'terminal_hold': False,
                            }
                            self.last_control_vals = dict(vals)
                            self.last_control_t = t
                            self.write_csv(now, pose, 'GUIDANCE_' + fb['control_mode'],
                                           t, vals, True, pose_dt)
                            self.publish_scalar_telemetry({
                                'R': R,
                                'sigma_deg': math.degrees(sigma),
                                'z_deg': math.degrees(z),
                                'chi_used': chi_used,
                                'chi_hat': self.chi_hat,
                                'chi_direct': chi_direct,
                                'chi_gap': chi_gap,
                                'rho_chi': fb['rho_chi'],
                                'reg_mu': fb['reg_mu'],
                                'q_c': fb['q_c'],
                                'qd': fb['qd'],
                                'h_deg': math.degrees(fb['h']),
                                'e_sigma_deg': math.degrees(fb['e_sigma']),
                                'u_budget': fb['u_budget'],
                                'u_profile': fb['u_profile'],
                                'u_raw': u_raw,
                                'u_cmd': u_cmd,
                                'omega_cmd': omega_cmd,
                                'omega_des': servo['omega_des'],
                                'omega_servo_pre': servo['omega_servo_pre'],
                                'omega_controller': servo['omega_controller'],
                                'omega_disturbance': servo['omega_disturbance'],
                                'disturbance_active': servo['disturbance_active'],
                                'disturbance_actuator_saturated': servo['disturbance_actuator_saturated'],
                                'omega_odom': servo['omega_odom'],
                                'omega_odom_filt': servo['omega_odom_filt'],
                                'yaw_rate_error': servo['yaw_rate_error'],
                                'omega_integral_term': servo['omega_integral_term'],
                                'yaw_integrator_active': servo['yaw_integrator_active'],
                                'u_actual_est': servo['u_actual_est'],
                                'speed_odom': self.actual_speed,
                                'speed_ref': self.V,
                                'speed_cmd': self.V_cmd_ff,
                            })

            # ----------------------------------------------------------
            # TERMINAL HOLD: also pose-synchronous.
            # ----------------------------------------------------------
            if self.state == self.STATE_TERMINAL_HOLD:
                t = max(0.0, (pose['stamp'] - self.guidance_start_time).to_sec())
                R, los, sigma, z = self.geometry_from_pose(
                    pose['x'], pose['y'], pose['yaw'])
                S_cmd = max(self.V * (self.T - t), 0.0)
                chi_direct = S_cmd - R

                if self.check_gate_crossing(pose, t):
                    self.publish_cmd(0.0, 0.0, dt_cmd, apply_slew=False)
                elif t >= self.T:
                    self.state = self.STATE_POST_T
                else:
                    v_cmd, omega = self.terminal_heading_controller(pose['yaw'])
                    servo = self.yaw_rate_servo(v_cmd, omega, dt_cmd)
                    omega_cmd = servo['omega_cmd']
                    u_hold_raw = omega / self.V if self.V > 1e-9 else 0.0
                    u_hold_cmd = servo['omega_des'] / self.V if self.V > 1e-9 else 0.0
                    self.peak_abs_u_cmd = max(self.peak_abs_u_cmd, abs(u_hold_cmd))
                    vals = {
                        'speed_ref': self.V, 'speed_cmd': v_cmd,
                        'R': R, 'los': los, 'sigma': sigma, 'z': z,
                        'S_cmd': S_cmd,
                        'chi_used': chi_direct,
                        'chi_direct': chi_direct,
                        'chi_hat': self.chi_hat if self.chi_hat is not None else float('nan'),
                        'chi_gap': ((self.chi_hat - chi_direct)
                                    if self.chi_hat is not None else float('nan')),
                        'u_raw': u_hold_raw,
                        'u_cmd': u_hold_cmd,
                        'omega_raw': omega,
                        'omega_cmd': omega_cmd,
                        'omega_des': servo['omega_des'],
                        'omega_odom': servo['omega_odom'],
                        'omega_odom_filt': servo['omega_odom_filt'],
                        'yaw_rate_error': servo['yaw_rate_error'],
                        'omega_integral_term': servo['omega_integral_term'],
                        'yaw_integrator_active': servo['yaw_integrator_active'],
                        'u_actual_est': servo['u_actual_est'],
                        'odom_age': servo['odom_age'],
                        'yaw_servo_active': servo['yaw_servo_active'],
                        'yaw_servo_saturated': servo['yaw_servo_saturated'],
                        'fov_margin_deg': math.degrees(self.sigma_F - abs(sigma)),
                        'curvature_margin': self.u_max_paper - abs(u_hold_cmd),
                        'paper_u_violation': False,
                        'hard_sat': False,
                        'terminal_hold': True,
                    }
                    self.last_control_vals = dict(vals)
                    self.last_control_t = t
                    self.write_csv(now, pose, 'TERMINAL_HOLD', t, vals, True, pose_dt)

            # ----------------------------------------------------------
            # POST-T: measurement only, still synchronized to pose time.
            # ----------------------------------------------------------
            if self.state == self.STATE_POST_T:
                t = max(0.0, (pose['stamp'] - self.guidance_start_time).to_sec())
                R, los, sigma, z = self.geometry_from_pose(
                    pose['x'], pose['y'], pose['yaw'])

                if self.check_gate_crossing(pose, t):
                    self.publish_cmd(0.0, 0.0, dt_cmd, apply_slew=False)
                elif t > self.T + self.post_T_timeout:
                    rospy.logerr('No gate crossing by T+%.2f s. Stop. At stop: R=%.3f m, '
                                 'x=%.3f, y=%.3f, yaw=%.2f deg',
                                 self.post_T_timeout, R, pose['x'], pose['y'],
                                 math.degrees(pose['yaw']))
                    self.state = self.STATE_ABORT
                else:
                    v_cmd, omega = self.terminal_heading_controller(pose['yaw'])
                    servo = self.yaw_rate_servo(v_cmd, omega, dt_cmd)
                    omega_cmd = servo['omega_cmd']
                    u_hold_raw = omega / self.V if self.V > 1e-9 else 0.0
                    u_hold_cmd = servo['omega_des'] / self.V if self.V > 1e-9 else 0.0
                    self.peak_abs_u_cmd = max(self.peak_abs_u_cmd, abs(u_hold_cmd))
                    vals = {
                        'speed_ref': self.V, 'speed_cmd': v_cmd,
                        'R': R, 'los': los, 'sigma': sigma, 'z': z,
                        'S_cmd': 0.0,
                        'chi_used': -R,
                        'chi_direct': -R,
                        'chi_hat': self.chi_hat if self.chi_hat is not None else float('nan'),
                        'chi_gap': ((self.chi_hat + R)
                                    if self.chi_hat is not None else float('nan')),
                        'u_raw': u_hold_raw,
                        'u_cmd': u_hold_cmd,
                        'omega_raw': omega,
                        'omega_cmd': omega_cmd,
                        'omega_des': servo['omega_des'],
                        'omega_odom': servo['omega_odom'],
                        'omega_odom_filt': servo['omega_odom_filt'],
                        'yaw_rate_error': servo['yaw_rate_error'],
                        'omega_integral_term': servo['omega_integral_term'],
                        'yaw_integrator_active': servo['yaw_integrator_active'],
                        'u_actual_est': servo['u_actual_est'],
                        'odom_age': servo['odom_age'],
                        'yaw_servo_active': servo['yaw_servo_active'],
                        'yaw_servo_saturated': servo['yaw_servo_saturated'],
                        'curvature_margin': self.u_max_paper - abs(u_hold_cmd),
                        'paper_u_violation': False,
                        'hard_sat': False,
                        'terminal_hold': True,
                    }
                    self.last_control_vals = dict(vals)
                    self.last_control_t = t
                    self.write_csv(now, pose, 'POST_T_MEASURE', t, vals, True, pose_dt)

            # Update the previous fresh sample only after all crossing logic.
            self.prev_processed_pose = dict(pose)

            if self.state == self.STATE_DONE:
                self.publish_cmd(0.0, 0.0, dt_cmd, apply_slew=False)
                rospy.loginfo('A3 completed. CSV: %s', self.csv_path)
                break

            if self.state == self.STATE_ABORT:
                self.publish_cmd(0.0, 0.0, dt_cmd, apply_slew=False)
                rospy.logerr('A3 aborted. CSV retained for diagnosis: %s', self.csv_path)
                rospy.logerr('sync diagnostics: max pose age=%.4f s, max fresh-pose dt=%.4f s, stale loops=%d',
                             self.max_pose_age, self.max_pose_dt, self.stale_loop_count)
                break

            self.rate.sleep()


if __name__ == '__main__':
    try:
        MotionBudgetPhaseFieldA3().run()
    except rospy.ROSInterruptException:
        pass

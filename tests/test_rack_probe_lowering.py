"""Offline regressions for the A1 rack-probe segmented lowering.

Simulates the r9 observation set: the wrist can follow a commanded descent while
the tube stays put (grasp slip), or both can under-track the command. Neither may
release the grasp, and the probe-only FollowTrajectory retime must stay opt-in.
The r10 set adds a native-accepted clearance segment whose immediate read-back is
still short: it must settle, re-measure, and keep the bounded feedback loop while
clearance and grasp hold, while real rejection and lost clearance still stop it.
The r11 set adds a single 1.28 mm hover-grasp movement still inside the 2 mm
observation bound: it gets exactly one bounded re-check (two finite windows and a
measured short axial lift) and still stops on drift, a wrist-only lift, a larger
movement, or broken suspension and entry geometry.
The r13 set adds the measured position hold built from the actual clamped
opening: a bounded closing preload must be commanded through the native
position-mode gripper API, the measured tube/TCP pair must stay stable and the
wrist still, and a successful target receipt with a swinging tube, an unavailable
or failed API, or a missing contract must stop before transit, lowering or
release.
The r14 set changes only how that hold is judged: r13's `target` completion
timed out because the captured tube stalls the finger short of the target, so
the probe requests `settled`. A genuine `target` or contact `stalled` receipt is
admitted only when it names the right arm/actuator in position mode, restored no
settings, was not target-clamped, and its finite actual position lies between
the measured opening and the commanded preload while measurably closing. A tube
still swinging, a timeout that restores the drive, clamped or wrong-executor
receipts, frozen/opening stalls and missing evidence must still stop the probe
before transit, lowering or release.
The r15 set changes only the receipt admission: r14 rejected a genuine contact
stall because its settled actual rested +0.00011253357 rad on the *open* side of
the measured opening. A stalled actual is now admitted within the server's own
0.002 rad position tolerance of the measured opening (or down to the commanded
preload), with the signed delta recorded but never used as holding evidence. A
significant retreat, over-closing past the preload, a non-inward target and every
anomalous receipt still stop the probe, and the measured tube/TCP window must
still prove the hold, so a receipt admitted at face value with a later tube swing
stops before transit.
The r16 set adds the cross-mode rest shift r15 measured: the velocity->position
switch moved the tube in the jaws once by 2.729 mm / 1.703 deg, almost entirely
lateral (local axial -0.104 mm), while the hold window itself stayed steady. That
bounded, clearly lateral shift of a clearly suspended tube gets exactly one real
4.5 mm rack-axis verification: both the measured wrist and the measured tube must
rise at least 2.25 mm, repeated same-step windows must keep the tube-in-wrist
transform within the usual 1 mm / 1 deg of the pre-lift steady baseline, and
clearance, uprightness and the measured opening must hold. A steady-state failure,
a shift outside the verification envelope, a wrist-only or accepted no-op lift,
over-travel, axial slip or missing data keeps the grip shut and stops the probe
before the lateral return, lowering or release.
The r17 set adds the one in-air re-centering of r16's lowering projection loss:
a natively accepted 8 mm segment with controlled tracking, the insertion grasp
within 0.432 mm / 0.0315 deg and the tube upright, but the projection at
1.448 mm while the tip was still 14.03 mm above the plate, gets exactly one
reuse of the accepted above-rack alignment. It keeps the original grasp
baseline, disables the internal re-check and adopts the corrected axis only
after the measured 0.88 mm and grasp gates; a deviation inside the plate mouth,
a slip, a planner rejection, a failed re-centering or a second identical
deviation stops before lowering resumes, and no limit is relaxed.
The r17 retime regression covers the first command step itself: the probe
slowdown must include the live measured start, not only the native plan's own
waypoints, so the measured->first command step is interpolated like every
other step (r17 left it at 0.006707906723022461 rad through a 3x retime).
The r19 set covers the r18 FK residual: both 8 mm lowering segments requested a
straight vertical TCP line and dispatched a joint plan whose own FK was about
0.9 mm short and 1 mm lateral (native first segment (-0.994, -0.066, -7.072) mm,
second (-0.889, -0.040, -7.126) mm) even though every native IK answer was
accepted under the 5 mm solver tolerance. The probe-only lowering marker makes
the server FK-score the continuous candidates against the requested pose and
gives the native solver exactly one bounded retry under a tight tolerance; an
off-line plan is rejected before dispatch, and the per-waypoint position and
lateral residuals are written to probe-exact-line.jsonl.
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import project_runtime_hooks as hooks


PROBE_PATH = Path(__file__).resolve().parents[2] / "task4_rack_probe_v1" / "rack_probe.py"
SPEC = importlib.util.spec_from_file_location("rack_probe_under_test", PROBE_PATH)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

SEAT = np.array([0.0, 0.0, 0.070])
TOP = 0.082
RACK_XYZ = np.array([0.16, -0.41, 0.73])
EVIDENCE_ENV = "GENIE_EPISODE_EVIDENCE"
# The G2 right gripper contract observed in r12/r13: the native command drives
# the outer-joint1 actuator, whose closed/opened travel is 0.91 rad (52 deg).
R_ACTUATOR = "idx72_gripper_r_outer_joint1"
R_JOINTS = ["idx71_gripper_r_inner_joint1", "idx72_gripper_r_outer_joint1",
            "idx74_gripper_r_inner_joint2", "idx75_gripper_r_outer_joint2"]
R_CLOSED = [-0.91, -0.91, 0.91, 0.91]
R_OPENED = [0.0, 0.0, 0.0, 0.0]
# Real r13 measurements: measured clamped opening, the 0.0091 rad preload target,
# and the position the captured tube actually let the finger reach before the
# 4 s target timeout. The settled receipt must accept exactly this contact stall.
R_MEASURED_RAD = -0.5877192616
R_TARGET_RAD = -0.5968192618
R_ACTUAL_RAD = -0.5881863236
R_STALLED_CLOSING_RAD = R_MEASURED_RAD - R_ACTUAL_RAD
R_GRIPPED_RAD = R_MEASURED_RAD
# Real r14 measurements: the force-limited settled hold stalled while resting
# +0.00011253357 rad on the *open* side of the measured opening, inside the
# 0.001328 rad spread over 31 samples. r14 read that sign as a regression.
R14_MEASURED_RAD = -0.5884485841
R14_TARGET_RAD = -0.5975485842
R14_ACTUAL_RAD = -0.5883360505
R14_SIGNED_DELTA_RAD = R14_ACTUAL_RAD - R14_MEASURED_RAD
R14_SAMPLE_SPREAD_RAD = 0.001328
# Real r15 cross-mode measurements: switching the same force-limited finger from
# the native velocity close to the position hold moved the tube in the jaws once
# by 2.729 mm / 1.703 deg, almost all lateral (local axial -0.104 mm). The hold
# window afterwards was steady, and the measured opening went .356403 -> .356636
# (an open-side rest of 0.000212 rad, inside the 0.002 rad admission tolerance).
R15_CROSS_MODE_TRANSLATION_M = 0.002729
R15_CROSS_MODE_ROTATION_DEG = 1.703
R15_CROSS_MODE_AXIAL_M = -0.000104
R15_CROSS_MODE_LATERAL_M = math.sqrt(
    R15_CROSS_MODE_TRANSLATION_M ** 2 - R15_CROSS_MODE_AXIAL_M ** 2)
R15_MEASURED_RATIO = 0.356403
R15_RATIO_AFTER = 0.356636
# Real r16 lowering measurements: the first 8 mm segment was natively accepted
# but the tube descended only 6.931 mm while the wrist descended 7.237 mm. The
# grasp moved 0.432 mm / 0.0315 deg from the insertion baseline (inside the
# 1 mm / 1 deg stop), the tube stayed at 0.0446 deg tilt, and the projection
# rose from 0.512 mm to 1.448 mm while the tip was still 14.03 mm above the
# plate. That is the true `alignment_lost`, not a slip.
R16_PROJECTED_ENTRY_M = 0.000512
R16_PROJECTED_FAILED_M = 0.001448
R16_TUBE_DROP_M = 0.006931
R16_WRIST_DROP_M = 0.007237
R16_GRIP_TRANSLATION_M = 0.000432
R16_GRIP_ROTATION_DEG = 0.0315
R16_TILT_DEG = 0.0446
R16_TIP_ABOVE_PLATE_M = 0.014026
R16_ENTRY_ABOVE_TOP_M = 0.020958
R16_EXTRA_LATERAL_M = R16_PROJECTED_FAILED_M - R16_PROJECTED_ENTRY_M
R16_GRASP_AXIAL_M = abs(R16_WRIST_DROP_M - R16_TUBE_DROP_M)
R16_GRASP_LATERAL_M = math.sqrt(R16_GRIP_TRANSLATION_M ** 2 - R16_GRASP_AXIAL_M ** 2)
R16_WRIST_LATERAL_M = R16_EXTRA_LATERAL_M - R16_GRASP_LATERAL_M


class FakeRobot:
    """Rigid, stuck, or under-tracking grasp driven by the commanded tube goal.

    ``lag_phases`` reproduces the r10 pose-read latency: FollowTrajectory accepts
    the segment but the tube pose read back immediately still shows the old pose,
    converging only on the next run_step. ``lag_flush`` selects what that settle
    does ("apply", "drop" the tube below the rack top, or "wrist_only" grasp slip).
    ``reject_phases`` makes the planner/continuity answer False for that phase.

    r11 adds a one-time relative grasp movement on selected hover moves (the tube
    still reaches the commanded goal but the wrist lands offset), an optional
    continued per-step drift during later settles, and a lift mode where the API
    moves the wrist while the tube does not follow. Tracking emulates the existing
    ProjectTrackObjects object/TCP trace that the re-check prefers.

    r17 adds the measured r16 lowering outcome (explicit tube and wrist offsets
    plus tilt on listed lowering moves) and the reused in-air correction modes
    ("apply", accepted "noop", planner "reject", or a one-time grasp slip).
    """

    def __init__(self, mode="rigid", ratio=1.0, journal=True, lag_phases=(),
                 lag_flush="apply", reject_phases=(), hover_height=None,
                 slip_moves=(), slip_translation_m=0.0, slip_rotation_deg=0.0,
                 drift_per_step_m=0.0, lift_mode="both", tracking=True,
                 cross_mode_shift_m=0.0, cross_mode_axial_m=0.0,
                 cross_mode_shift_deg=0.0, cross_mode_lift_mode="both",
                 lowering_shift_moves=(), lowering_tube_offset_m=(0.0, 0.0, 0.0),
                 lowering_wrist_offset_m=(0.0, 0.0, 0.0),
                 lowering_tube_tilt_deg=0.0, lowering_wrist_tilt_deg=0.0,
                 alignment_mode="apply", alignment_slip_m=0.0):
        self.rack = np.eye(4)
        self.rack[:3, 3] = RACK_XYZ
        self.seat = SEAT.copy()
        self.top = TOP
        self.grasp = np.eye(4)
        self.tube = np.eye(4)
        self.tube[:3, 3] = RACK_XYZ + SEAT
        self.wrist = self.tube @ np.linalg.inv(self.grasp)
        self.mode = mode
        self.ratio = ratio
        self.released = False
        self.retime_seen = []
        self.sim_time = 0
        self.journal = journal
        self.lag_phases = tuple(lag_phases)
        self.lag_flush = lag_flush
        self.reject_phases = tuple(reject_phases)
        self.pending = None
        self.pick_offset = np.zeros(2)
        self.hover_height = self.top + 0.020 if hover_height is None else hover_height
        self.slip_moves = set(slip_moves)
        self.slip_translation_m = slip_translation_m
        self.slip_rotation_deg = slip_rotation_deg
        self.slip_move_count = 0
        self.slipped = False
        self.drift_per_step_m = drift_per_step_m
        self.lift_mode = lift_mode
        self.tracking = tracking
        self.track_paths = {}
        self.track_tcp = None
        self.scene_info = {"project_centrifuge_rack_probe": {
            "A1_tip_rack_m": SEAT.tolist(), "rack_plate_top_m": TOP, "retime_step_rad": 0.004}}
        self.client = self
        # r13: the right gripper contract, the measured grip, and the hold modes.
        self.gripper_contract_mode = "ok"
        self.gripper_hold_result = "ok"
        self.gripper_hold_swing_m = 0.0
        self.gripper_hold_wrist_drift_m = 0.0
        self.gripper_hold_phase = 0.0
        self.gripper_hold_offset = 0.0
        self.gripper_position = R_GRIPPED_RAD
        self.gripper_mode = None
        self.gripper_command = None
        # r16: the one-time cross-mode rest shift applied by the position switch
        # (local frame: x lateral, z along the tube) and how the short lift moves.
        self.cross_mode_shift_m = cross_mode_shift_m
        self.cross_mode_axial_m = cross_mode_axial_m
        self.cross_mode_shift_deg = cross_mode_shift_deg
        self.cross_mode_lift_mode = cross_mode_lift_mode
        self.cross_mode_applied = False
        # r17: the measured r16 lowering anomaly (a one-time lateral/vertical
        # outcome on listed lowering moves) and how the in-air correction moves.
        self.lowering_shift_moves = set(lowering_shift_moves)
        self.lowering_tube_offset_m = np.asarray(lowering_tube_offset_m, dtype=float)
        self.lowering_wrist_offset_m = np.asarray(lowering_wrist_offset_m, dtype=float)
        self.lowering_tube_tilt_deg = lowering_tube_tilt_deg
        self.lowering_wrist_tilt_deg = lowering_wrist_tilt_deg
        self.lowering_move_count = 0
        self.alignment_mode = alignment_mode
        self.alignment_slip_m = alignment_slip_m

    def get_ee_pose(self, arm):
        return self.wrist.copy()

    def get_object_prim_path(self, name):
        return f"/World/Objects/{name}/entity"

    def get_joint_positions(self):
        return {name: (self.gripper_position if name == R_ACTUATOR else 0.0)
                for name in R_JOINTS}

    def control_gripper(self, arm, opening_ratio, speed=None, max_effort=None,
                        mode=None, stiffness=None, damping=None, tolerance=None,
                        timeout=None, minimum_duration=None, completion=None,
                        stall_time=None):
        self.gripper_command = {
            "arm": arm, "opening_ratio": opening_ratio, "speed": speed,
            "max_effort": max_effort, "mode": mode, "stiffness": stiffness,
            "damping": damping, "tolerance": tolerance, "timeout": timeout,
            "minimum_duration": minimum_duration, "completion": completion,
            "stall_time": stall_time}
        result = self.gripper_hold_result
        if result == "unavailable":
            raise RuntimeError("native gripper control is unavailable")
        if result == "rejected":
            return {"success": False, "reason": "timeout", "settings_restored": True}
        index = R_JOINTS.index(R_ACTUATOR)
        span = R_OPENED[index] - R_CLOSED[index]
        requested = R_CLOSED[index] + float(np.clip(opening_ratio, 0.0, 1.0)) * span
        before = float(self.gripper_position)
        target = float(requested)
        # r14/r15: a settled hold on the captured tube stops short of the target.
        reason, actual = "stalled", before - R_STALLED_CLOSING_RAD
        if result in ("target", "overclose"):
            reason, actual = "target", target
        elif result == "r14_stall":
            # r15: the settled actual rested +0.00011253357 rad on the open side
            # of the measured opening; that is a genuine contact stall.
            actual = before + R14_SIGNED_DELTA_RAD
        elif result == "no_contact_stall":
            # Resting exactly at the measured opening: no signed displacement.
            actual = before
        elif result == "opening_regressed":
            # A significant retreat, past the server's 0.002 rad tolerance.
            actual = before + probe.GRIPPER_HOLD_TOLERANCE_RAD + 0.0005
        elif result == "beyond_preload":
            actual = target - 0.0002
        elif result == "r15_open_stall":
            # r15: .356403 -> .356636, i.e. 0.000212 rad on the open side of the
            # measured opening; still inside the server's 0.002 rad tolerance.
            actual = before + (R15_RATIO_AFTER - R15_MEASURED_RATIO) * span
        receipt = {
            "success": True, "reason": reason, "arm": arm, "mode": mode,
            "actuator": R_ACTUATOR, "units": "rad",
            "target_position": target, "requested_target": float(requested),
            "target_clamped": False, "actual_position": float(actual),
            "position_error": abs(target - float(actual)),
            "elapsed_seconds": 0.0, "max_effort": max_effort,
            "settings_restored": False}
        if result == "timeout_restored":
            receipt.update(reason="timeout", settings_restored=True,
                           actual_position=before)
        elif result == "missing_actual":
            receipt.pop("actual_position")
        elif result == "nonfinite_actual":
            receipt["actual_position"] = float("nan")
        elif result == "missing_settings_restored":
            receipt.pop("settings_restored")
        elif result == "clamped":
            receipt["target_clamped"] = True
        elif result == "wrong_arm":
            receipt["arm"] = "left"
        elif result == "wrong_actuator":
            receipt["actuator"] = "idx31_gripper_l_outer_joint1"
        elif result == "wrong_mode":
            receipt["mode"] = "velocity"
        self.gripper_position = float(actual)
        if result == "overclose":
            # The receipt reached its target, but the measured finger later
            # overshoots the commanded preload; the after-window opening gate
            # must catch what the receipt itself could not.
            self.gripper_position = float(target - 0.05 * span)
        if (mode == "position" and not self.cross_mode_applied
                and (self.cross_mode_shift_m or self.cross_mode_axial_m
                     or self.cross_mode_shift_deg)):
            # r16: the velocity->position switch moves the tube in the jaws once
            # while the arm is actively held still. The shift is in the jaws'
            # local frame, so its z component is the local axial shift.
            shift = np.eye(4)
            shift[:3, :3] = Rotation.from_euler(
                "z", self.cross_mode_shift_deg, degrees=True).as_matrix()
            shift[0, 3] = self.cross_mode_shift_m
            shift[2, 3] = self.cross_mode_axial_m
            self.grasp = self.grasp @ shift
            self.tube = self.wrist @ self.grasp
            self.cross_mode_applied = True
        self.gripper_mode = mode
        return receipt

    def command_any(self, command):
        if command.get("command") == "ProjectGripperConfiguration":
            if self.gripper_contract_mode != "ok":
                return {"success": False}
            return {"success": True, "grippers": {"right": {
                "joint_names": list(R_JOINTS), "actuator": R_ACTUATOR,
                "closed_positions": list(R_CLOSED),
                "opened_positions": list(R_OPENED)}}}
        if command.get("command") != "ProjectTrackObjects":
            return {"success": False}
        if not self.tracking:
            return {"success": False}
        self.track_paths = command.get("paths", {})
        self.track_tcp = command.get("tcp_arm")
        return {"success": True, "tracked": list(self.track_paths)}

    def run_step(self, count):
        if self.pending is not None:
            goal, self.pending = self.pending, None
            if self.lag_flush == "drop":
                goal = goal.copy()
                goal[2, 3] -= 0.030
            if self.lag_flush == "wrist_only":
                self.wrist = goal @ np.linalg.inv(self.grasp)
            else:
                self.tube = goal
                self.wrist = self.tube @ np.linalg.inv(self.grasp)
        for _ in range(count):
            if self.slipped and self.drift_per_step_m:
                step = np.eye(4)
                step[0, 3] = self.drift_per_step_m
                self.grasp = self.grasp @ step
                self.wrist = self.tube @ np.linalg.inv(self.grasp)
            if self.gripper_hold_swing_m and self.gripper_mode == "position":
                # r12: the command holds a target while the tube keeps swinging
                # in the jaws; the wrist itself does not move.
                self.gripper_hold_phase += 0.45
                offset = self.gripper_hold_swing_m * np.sin(self.gripper_hold_phase)
                self.tube[:3, 3] += np.array([offset - self.gripper_hold_offset, 0.0, 0.0])
                self.gripper_hold_offset = offset
            if self.gripper_hold_wrist_drift_m and self.gripper_mode == "position":
                shift = np.array([self.gripper_hold_wrist_drift_m, 0.0, 0.0])
                self.wrist[:3, 3] += shift
                self.tube[:3, 3] += shift
            if self.track_tcp and self.track_paths:
                path = Path(os.environ[EVIDENCE_ENV]) / "object-physics-120hz.jsonl"
                row = {"sim_time": self.sim_time,
                       "poses": {"tube_0": self.tube.tolist(), "tcp": self.wrist.tolist()}}
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                self.sim_time += 1
        return None

    def follow_trajectory(self, actor, waypoints, arm=None, trajectory_config=None):
        flag = Path(os.environ.get(EVIDENCE_ENV, "")) / probe.PROBE_RETIME_FLAG
        armed = json.loads(flag.read_text(encoding="utf-8"))["step_rad"] if flag.is_file() else None
        self.retime_seen.append(armed)
        if armed is not None and self.journal:
            # Mirror the server hook's continuity journal for the channel check.
            self.sim_time += 1
            row = {"retime_target_rad": armed, "passed": True, "sim_time": self.sim_time}
            with (Path(os.environ[EVIDENCE_ENV]) / "local-joint-plan-continuity.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        phase = ""
        if trajectory_config is not None:
            phase = trajectory_config.kwargs.get("action_description", {}).get("en", "")
        exact_flag = Path(os.environ.get(EVIDENCE_ENV, "")) / probe.PROBE_EXACT_LINE_FLAG
        if (self.journal and exact_flag.is_file()
                and "rack_probe_lower_A1_segment_" in phase):
            # Mirror the server hook's per-plan exact-line record so the probe's
            # channel check runs through the same evidence contract.
            payload = json.loads(exact_flag.read_text(encoding="utf-8"))
            self.sim_time += 1
            row = {"stage": "plan", "phase": payload.get("phase"),
                   "position_tolerance_m": payload.get("position_tolerance_m"),
                   "plan": {"passed": True}, "sim_time": self.sim_time}
            with (Path(os.environ[EVIDENCE_ENV]) / "probe-exact-line.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        if any(name in phase for name in self.reject_phases):
            return False
        target = np.asarray(waypoints[-1], dtype=float)
        goal = np.eye(4)
        goal[:3, :3] = Rotation.from_quat(np.r_[target[4:7], target[3]]).as_matrix()
        goal[:3, 3] = target[:3]
        if "rack_probe_gripper_hold_cross_mode_lift" in phase:
            if self.cross_mode_lift_mode == "noop":
                # The command is accepted but nothing physically moves.
                return True
            if self.cross_mode_lift_mode == "wrist_only":
                self.wrist = goal @ np.linalg.inv(self.grasp)
                return True
            if self.cross_mode_lift_mode == "over":
                goal[2, 3] += 0.0025
            if self.cross_mode_lift_mode == "axial_slip":
                # The tube slides 1.5 mm down the jaws while the wrist obeys.
                slip = np.eye(4)
                slip[2, 3] = -0.0015
                self.wrist = goal @ np.linalg.inv(self.grasp)
                self.grasp = self.grasp @ slip
                self.tube = self.wrist @ self.grasp
                return True
        if any(name in phase for name in self.lag_phases):
            # Native acceptance lands first; the read-back pose lags until run_step.
            self.pending = goal
            return True
        if probe.AIR_CORRECTION_PHASE in phase:
            # r17: the reused above-rack alignment. "apply" moves the tube to the
            # commanded horizontal goal and keeps the grasp; "noop" accepts the
            # plan without moving; "reject" fails the planner/continuity answer.
            if self.alignment_mode == "noop":
                return True
            if self.alignment_mode == "reject":
                return False
            self.tube = goal
            self.wrist = self.tube @ np.linalg.inv(self.grasp)
            if self.alignment_slip_m:
                slip = np.eye(4)
                slip[0, 3] = self.alignment_slip_m
                self.grasp = self.grasp @ slip
                self.wrist = self.tube @ np.linalg.inv(self.grasp)
                self.alignment_slip_m = 0.0
            return True
        if "rack_probe_lower_A1_segment_" in phase:
            self.lowering_move_count += 1
            if self.lowering_move_count in self.lowering_shift_moves:
                # r17: one measured lowering outcome, expressed against the
                # commanded endpoint (the tube and wrist that should have landed
                # there), so the tube/wrist drops and the grasp shift are exact.
                tube_target = goal.copy()
                tube_target[:3, 3] += self.lowering_tube_offset_m
                if self.lowering_tube_tilt_deg:
                    tube_target[:3, :3] = tube_target[:3, :3] @ Rotation.from_euler(
                        "x", self.lowering_tube_tilt_deg, degrees=True).as_matrix()
                wrist_target = goal.copy()
                wrist_target[:3, 3] += self.lowering_wrist_offset_m
                if self.lowering_wrist_tilt_deg:
                    wrist_target[:3, :3] = wrist_target[:3, :3] @ Rotation.from_euler(
                        "x", self.lowering_wrist_tilt_deg, degrees=True).as_matrix()
                self.tube = tube_target
                self.wrist = wrist_target
                self.grasp = np.linalg.inv(wrist_target) @ tube_target
                return True
        if actor == "gripper":
            self.wrist[:3, 3] = goal[:3, 3]
            return True
        if (self.lift_mode == "wrist_only" and "grasp_recheck" in phase
                and phase.endswith("_lift")):
            # The API moves the wrist; the tube stays in the jaws' old place.
            self.wrist = goal @ np.linalg.inv(self.grasp)
            return True
        downward = goal[2, 3] < self.tube[2, 3] - 1e-9
        if self.mode == "tube_stuck" and downward:
            # The wrist obeys, the tube does not: the grasp-relative pose drifts.
            self.wrist = goal @ np.linalg.inv(self.grasp)
            return True
        if self.mode == "ratio" and downward:
            wrist_goal = goal @ np.linalg.inv(self.grasp)
            self.wrist[:3, 3] += self.ratio * (wrist_goal[:3, 3] - self.wrist[:3, 3])
            self.tube = self.wrist @ self.grasp
            return True
        self.tube = goal
        self.wrist = self.tube @ np.linalg.inv(self.grasp)
        if "rack_probe_return_above_A1" in phase:
            # The tube reaches the commanded goal; the relative grasp moves once
            # (or on the listed hover moves, for the once-only re-check test).
            self.slip_move_count += 1
            if self.slip_move_count in self.slip_moves:
                delta = np.eye(4)
                delta[:3, :3] = Rotation.from_euler(
                    "z", self.slip_rotation_deg, degrees=True).as_matrix()
                delta[0, 3] = self.slip_translation_m
                self.grasp = self.grasp @ delta
                self.wrist = self.tube @ np.linalg.inv(self.grasp)
                self.slipped = True
        return True


class FakeOps:
    def __init__(self):
        self.rows = []
        self.released = False

    def pose(self, robot, name):
        frame = {"rack": robot.rack, "tube_0": robot.tube}[name]
        return frame.copy()

    def note(self, robot, phase, **data):
        self.rows.append({"phase": phase, **data})

    @staticmethod
    def description(text):
        return {"zh": text, "en": text}

    class FollowTrajectoryConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def pick(self, robot, name, arm, axis=2, offset=None, custom_pose_options=None):
        local = np.linalg.inv(robot.rack) @ robot.tube
        hover = local.copy()
        hover[2, 3] = robot.hover_height
        hover[:2, 3] += robot.pick_offset
        robot.tube = robot.rack @ hover
        robot.wrist = robot.tube @ np.linalg.inv(robot.grasp)
        return True

    def release(self, robot, arm, gentle=False):
        self.released = True
        robot.released = True


class LoweringTests(unittest.TestCase):
    def setUp(self):
        self.evidence = tempfile.TemporaryDirectory()
        self.addCleanup(self.evidence.cleanup)
        self.addCleanup(os.environ.pop, EVIDENCE_ENV, None)
        os.environ[EVIDENCE_ENV] = self.evidence.name
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def tearDown(self):
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def observation(self, robot):
        return lambda: (robot.rack.copy(), robot.tube.copy(),
                        probe.rack_state(robot.rack, robot.tube, robot.seat))

    def verdict(self, ops):
        return next(row for row in ops.rows if row["phase"] == "rack_probe_lower_A1_axis_verdict")

    def test_segmented_descent_reaches_depth_and_releases(self):
        robot, ops = FakeRobot(), FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))
        verdict = self.verdict(ops)
        self.assertEqual(verdict["stop_reason"], "depth_reached")
        self.assertTrue(verdict["depth_reached"])
        self.assertEqual(verdict["segments"], 4)
        self.assertAlmostEqual(verdict["tube_drop_m"], verdict["commanded_drop_m"], places=6)
        self.assertLess(verdict["grip_translation_delta_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertTrue(ops.released)
        # The probe-only retime flag lives only for the lowering phase.
        self.assertFalse((Path(self.evidence.name) / probe.PROBE_RETIME_FLAG).exists())
        self.assertEqual(robot.retime_seen[0], 0.004)  # first lowering plan
        self.assertIsNone(robot.retime_seen[-1])  # withdrawal runs after disarm
        self.assertEqual(verdict["retime_plans_seen"], 4)
        self.assertTrue(verdict["retime_channel_ok"])
        segments = [row for row in ops.rows
                    if row["phase"].startswith("rack_probe_lower_A1_segment_") and "stop_reason" in row]
        self.assertEqual(len(segments), 4)
        for row in segments:
            self.assertEqual(row["stop_reason"], None)
            self.assertAlmostEqual(row["tube_minus_wrist_drop_m"], 0.0, places=6)
            self.assertAlmostEqual(row["tracking_ratio"], 1.0, places=6)

    def test_wrist_descends_while_tube_stuck_stops_before_release(self):
        robot = FakeRobot(mode="tube_stuck")
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        verdict = self.verdict(ops)
        self.assertEqual(verdict["stop_reason"], "grip_slip")
        self.assertEqual(verdict["segments"], 1)
        # Wrist obeyed the command, the tube did not move: a pure grasp slip.
        self.assertAlmostEqual(verdict["wrist_drop_m"], 0.008, places=6)
        self.assertAlmostEqual(verdict["tube_drop_m"], 0.0, places=6)
        self.assertGreater(verdict["grip_translation_delta_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertLess(verdict["grip_translation_delta_m"], 0.040)  # stopped well before 40 mm
        self.assertFalse(ops.released)
        self.assertFalse(robot.released)
        local = (np.linalg.inv(robot.rack) @ robot.tube)[:3, 3]
        self.assertAlmostEqual(local[2], TOP + 0.020, places=6)

    def test_under_tracking_wrist_and_tube_is_not_called_slip(self):
        robot = FakeRobot(mode="ratio", ratio=0.2)
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        verdict = self.verdict(ops)
        self.assertEqual(verdict["stop_reason"], "tracking_stalled")
        self.assertLess(verdict["grip_translation_delta_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertLess(verdict["tube_drop_m"], 0.5 * verdict["commanded_drop_m"])
        self.assertFalse(ops.released)

    def test_alignment_lost_before_any_segment(self):
        robot = FakeRobot()
        ops = FakeOps()
        # A 1.5 mm lateral offset already breaks the 0.88 mm static criterion.
        robot.tube[:3, 3] = RACK_XYZ + SEAT + np.array([0.0015, 0.0, 0.032])
        robot.wrist = robot.tube @ np.linalg.inv(robot.grasp)
        placed, summary = probe.lower_along_a1_axis(
            robot, ops, self.observation(robot), robot.seat, robot.top)
        self.assertFalse(placed)
        self.assertEqual(summary["segments"], 0)
        self.assertEqual(summary["stop_reason"], "alignment_lost")
        self.assertFalse(ops.released)

    def test_unobserved_retime_channel_is_not_reported_as_slow(self):
        robot, ops = FakeRobot(journal=False), FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        verdict = self.verdict(ops)
        self.assertEqual(verdict["stop_reason"], "depth_reached")
        self.assertEqual(verdict["retime_plans_seen"], 0)
        self.assertFalse(verdict["retime_channel_ok"])
        self.assertFalse(ops.released)

    def test_forty_millimetre_grasp_drift_is_classified_as_slip(self):
        reason = probe.insertion_stop_reason(
            followed=True, commanded_drop=0.008, wrist_drop=0.008, tube_drop=0.0,
            grip_translation=0.040, grip_rotation=4.13,
            projected_error=0.0002, tilt_deg=0.5)
        self.assertEqual(reason, "grip_slip")


class AlignmentSettleTests(unittest.TestCase):
    """r10: a native-accepted clearance segment read back still 4.47 mm short.

    The correction must wait and re-measure, keep the bounded feedback loop, and
    still stop on real rejection, lost clearance, or a lost grasp. The lowering
    admits only the measured entry condition, never the immediate stale read.
    """

    def setUp(self):
        self.evidence = tempfile.TemporaryDirectory()
        self.addCleanup(self.evidence.cleanup)
        self.addCleanup(os.environ.pop, EVIDENCE_ENV, None)
        self.addCleanup(os.environ.pop, hooks.PROBE_RETIME_ENV, None)
        os.environ[EVIDENCE_ENV] = self.evidence.name
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def tearDown(self):
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def phased(self, ops, phase):
        return [row for row in ops.rows if row["phase"] == phase]

    def gate(self, ops, phase):
        return next(row for row in ops.rows if row["phase"] == phase)

    def test_stale_accepted_segment_waits_then_admits_measured_entry(self):
        robot = FakeRobot(lag_phases=("rack_probe_return_above_A1",))
        robot.pick_offset = np.array([0.004470, 0.0])
        ops = FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))

        immediate = self.phased(ops, "rack_probe_return_above_A1_1")[0]
        # The segment itself is accepted, but its immediate read is not convergence.
        self.assertTrue(immediate["accepted"])
        self.assertFalse(immediate["passed"])
        self.assertAlmostEqual(immediate["endpoint_error_m"], 0.004470, places=5)
        self.assertGreater(immediate["endpoint_error_m"], 0.004)

        settle = self.phased(ops, "rack_probe_return_above_A1_settle_1")[0]
        self.assertTrue(settle["native_accepted"])
        self.assertFalse(settle["immediate_passed"])
        self.assertTrue(settle["settled_passed"])
        self.assertLessEqual(settle["endpoint_error_m"], 0.004)
        self.assertLess(settle["grip_translation_delta_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertIsNone(settle["stop_reason"])
        # The measured barrel-sweep entry condition holds before lowering.
        self.assertLess(settle["projected_error_m"], probe.A1_RADIAL_CLEARANCE_M)
        self.assertGreater(settle["tip_height_m"], TOP + 0.004)

        # The settled observation alone ended the correction: no blind retry.
        self.assertEqual(self.phased(ops, "rack_probe_return_above_A1_2"), [])
        verdict = self.gate(ops, "rack_probe_lower_A1_axis_verdict")
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["stop_reason"], "depth_reached")
        self.assertTrue(ops.released)
        # An unchanged grasp never enters the r11 re-check.
        self.assertEqual(self.phased(ops, "rack_probe_grasp_recheck_"), [])

    def test_bounded_feedback_continues_across_attempts_to_entry(self):
        # A 12 mm post-pick offset needs the clipped 8 mm segment plus one more
        # bounded correction; the stale first read must not abandon the loop.
        robot = FakeRobot(lag_phases=("rack_probe_return_above_A1",))
        robot.pick_offset = np.array([0.012000, 0.0])
        ops = FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))

        first = self.phased(ops, "rack_probe_return_above_A1_1")[0]
        self.assertTrue(first["accepted"])
        self.assertFalse(first["passed"])
        self.assertAlmostEqual(first["endpoint_error_m"], 0.008000, places=5)
        second = self.phased(ops, "rack_probe_return_above_A1_2")[0]
        self.assertTrue(second["accepted"])
        self.assertAlmostEqual(second["endpoint_error_m"], 0.004000, places=5)

        second_settle = self.phased(ops, "rack_probe_return_above_A1_settle_2")[0]
        self.assertTrue(second_settle["settled_passed"])
        self.assertLess(second_settle["projected_error_m"], probe.A1_RADIAL_CLEARANCE_M)
        self.assertIsNone(second_settle["stop_reason"])
        self.assertEqual(self.phased(ops, "rack_probe_return_above_A1_3"), [])

        verdict = self.gate(ops, "rack_probe_lower_A1_axis_verdict")
        self.assertTrue(verdict["passed"])
        self.assertTrue(ops.released)

    def test_native_rejection_stops_without_waiting(self):
        robot = FakeRobot(reject_phases=("rack_probe_return_above_A1",))
        robot.pick_offset = np.array([0.004470, 0.0])
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        stop = self.phased(ops, "rack_probe_return_above_A1_stop_1")[0]
        self.assertFalse(stop["native_accepted"])
        self.assertEqual(stop["stop_reason"], "follow_rejected")
        self.assertEqual(self.phased(ops, "rack_probe_return_above_A1_settle_1"), [])
        self.assertEqual(self.phased(ops, "rack_probe_return_above_A1_2"), [])
        self.assertFalse(self.gate(ops, "rack_probe_A1_alignment")["passed"])
        self.assertFalse(ops.released)
        self.assertFalse(robot.released)

    def test_settle_that_leaves_clearance_stops_before_lowering(self):
        robot = FakeRobot(lag_phases=("rack_probe_return_above_A1",), lag_flush="drop")
        robot.pick_offset = np.array([0.004470, 0.0])
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        settle = self.phased(ops, "rack_probe_return_above_A1_settle_1")[0]
        self.assertEqual(settle["stop_reason"], "clearance_lost")
        self.assertLessEqual(settle["tip_height_m"], TOP + 0.004)
        # Dropping out of clearance must not be followed by more corrections.
        self.assertEqual(self.phased(ops, "rack_probe_return_above_A1_2"), [])
        self.assertEqual([row for row in ops.rows
                          if row["phase"].startswith("rack_probe_lower_A1_segment_")], [])
        self.assertFalse(self.gate(ops, "rack_probe_A1_alignment")["passed"])
        self.assertFalse(ops.released)

    def test_settle_that_slips_the_grasp_stops_before_lowering(self):
        robot = FakeRobot(lag_phases=("rack_probe_return_above_A1",), lag_flush="wrist_only")
        robot.pick_offset = np.array([0.004470, 0.0])
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        settle = self.phased(ops, "rack_probe_return_above_A1_settle_1")[0]
        self.assertEqual(settle["stop_reason"], "grip_slip")
        self.assertGreater(settle["grip_translation_delta_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertEqual(self.phased(ops, "rack_probe_return_above_A1_2"), [])
        self.assertFalse(ops.released)


class HoverGraspRecheckTests(unittest.TestCase):
    """r11: a single hover-grasp movement of 1.2817 mm / 0.257 deg.

    That one measurement is just over the 1 mm stop and gets exactly one bounded
    re-check: two finite windows on the tube-in-wrist transform, then a short
    axial lift where the measured wrist and tube must both rise before the
    0.88 mm projection and clearance are re-tested. Continued drift, a wrist-only
    lift, a movement past the 2 mm observation bound, or a near-hole/broken entry
    condition keeps the original hard stop. The re-check never proves A1 return.
    """

    def setUp(self):
        self.evidence = tempfile.TemporaryDirectory()
        self.addCleanup(self.evidence.cleanup)
        self.addCleanup(os.environ.pop, EVIDENCE_ENV, None)
        os.environ[EVIDENCE_ENV] = self.evidence.name
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def tearDown(self):
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def rows(self, ops, prefix):
        return [row for row in ops.rows if str(row["phase"]).startswith(prefix)]

    def settle(self, ops, index):
        return next(row for row in ops.rows
                    if row["phase"] == f"rack_probe_return_above_A1_settle_{index}")

    def near_threshold_robot(self, **kwargs):
        robot = FakeRobot(slip_moves=(1,), slip_translation_m=0.0012817,
                          slip_rotation_deg=0.257, **kwargs)
        robot.pick_offset = np.array([0.004470, 0.0])
        return robot

    def test_single_near_threshold_move_is_rechecked_and_continues(self):
        robot, ops = self.near_threshold_robot(), FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))

        settle = self.settle(ops, 1)
        self.assertAlmostEqual(settle["grip_translation_delta_m"], 0.0012817, places=6)
        self.assertIsNotNone(settle["recheck"])
        self.assertTrue(settle["recheck"]["passed"])
        self.assertIsNone(settle["stop_reason"])
        # Exactly one re-check: the loop leaves the hover after the measured entry
        # condition holds, so no repeat is attempted.
        windows = self.rows(ops, "rack_probe_grasp_recheck_1_window_")
        self.assertEqual(len(windows), 2)
        self.assertTrue(all(row["tracked_samples"] for row in windows))
        self.assertLessEqual(
            max(row["drift_translation_m"] for row in windows),
            probe.REVERIFY_DRIFT_TRANSLATION_M)
        self.assertLessEqual(
            max(row["cumulative_translation_m"] for row in windows),
            probe.REVERIFY_TRANSLATION_LIMIT_M)

        lift = next(row for row in ops.rows
                    if row["phase"] == "rack_probe_grasp_recheck_1_lift_result")
        self.assertTrue(lift["native_accepted"])
        self.assertIsNone(lift["stop_reason"])
        # Both ends must be measured to rise, not merely accepted by the API.
        self.assertAlmostEqual(lift["wrist_rise_m"], probe.REVERIFY_LIFT_M, places=6)
        self.assertAlmostEqual(lift["tube_rise_m"], probe.REVERIFY_LIFT_M, places=6)
        self.assertLess(lift["projected_error_m"], probe.A1_RADIAL_CLEARANCE_M)
        self.assertGreater(lift["tip_height_m"], TOP + 0.004)

        verdict = next(row for row in ops.rows
                       if row["phase"] == "rack_probe_lower_A1_axis_verdict")
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["stop_reason"], "depth_reached")
        self.assertTrue(ops.released)
        self.assertFalse((Path(self.evidence.name) / probe.PROBE_RETIME_FLAG).exists())

    def test_recheck_measures_tube_and_wrist_without_tracker(self):
        robot = self.near_threshold_robot(tracking=False)
        ops = FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))
        windows = self.rows(ops, "rack_probe_grasp_recheck_1_window_")
        self.assertEqual(len(windows), 2)
        # Without the native trace the window still measures the tube in the
        # wrist frame rather than reading the wrist alone.
        self.assertFalse(any(row["tracked_samples"] for row in windows))
        self.assertTrue(self.settle(ops, 1)["recheck"]["passed"])
        self.assertTrue(ops.released)

    def test_continued_drift_keeps_the_grasp_shut(self):
        # 0.019 mm per physics step: each window moves past the drift threshold
        # while the total stays inside the 2 mm bound, so the second window
        # alone still sees a live slip.
        robot = self.near_threshold_robot(drift_per_step_m=0.000019)
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        settle = self.settle(ops, 1)
        self.assertEqual(settle["stop_reason"], "grip_slip")
        self.assertEqual(settle["recheck"]["stop_reason"], "grip_slip")
        windows = self.rows(ops, "rack_probe_grasp_recheck_1_window_")
        self.assertEqual(len(windows), 2)
        self.assertGreater(windows[1]["drift_translation_m"],
                           probe.REVERIFY_DRIFT_TRANSLATION_M)
        self.assertTrue(windows[1]["drifting"])
        self.assertLessEqual(windows[1]["cumulative_translation_m"],
                             probe.REVERIFY_TRANSLATION_LIMIT_M)
        self.assertEqual(self.rows(ops, "rack_probe_grasp_recheck_1_lift_result"), [])
        self.assertFalse(self.rows(ops, "rack_probe_lower_A1_segment_"))
        self.assertFalse(ops.released)

    def test_wrist_lift_without_tube_rise_is_rejected(self):
        robot = self.near_threshold_robot(lift_mode="wrist_only")
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        lift = next(row for row in ops.rows
                    if row["phase"] == "rack_probe_grasp_recheck_1_lift_result")
        self.assertTrue(lift["native_accepted"])
        self.assertEqual(lift["stop_reason"], "grip_slip")
        self.assertGreater(lift["wrist_rise_m"],
                           probe.REVERIFY_LIFT_MIN_FRACTION * probe.REVERIFY_LIFT_M)
        self.assertLess(lift["tube_rise_m"],
                        probe.REVERIFY_LIFT_MIN_FRACTION * probe.REVERIFY_LIFT_M)
        self.assertEqual(self.settle(ops, 1)["stop_reason"], "grip_slip")
        self.assertFalse(ops.released)

    def test_larger_move_is_not_rechecked(self):
        robot = FakeRobot(slip_moves=(1,), slip_translation_m=0.0025000,
                          slip_rotation_deg=0.257)
        robot.pick_offset = np.array([0.004470, 0.0])
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        settle = self.settle(ops, 1)
        self.assertEqual(settle["stop_reason"], "grip_slip")
        self.assertIsNone(settle["recheck"])
        self.assertEqual(self.rows(ops, "rack_probe_grasp_recheck_"), [])
        self.assertFalse(ops.released)

    def test_recheck_requires_suspension_and_intact_entry(self):
        state = {"tip_height_m": 0.102, "tilt_deg": 0.1}
        eligible = dict(grip_translation=0.0013, grip_rotation=0.3, state=state,
                        projected_error=0.0003, half_sweep=0.0002, top=TOP)
        self.assertTrue(probe.recheck_eligible(**eligible))
        # Only the near-threshold band opens the re-check.
        self.assertFalse(probe.recheck_eligible(**{**eligible, "grip_translation": 0.0010}))
        self.assertFalse(probe.recheck_eligible(**{**eligible, "grip_translation": 0.0021}))
        self.assertFalse(probe.recheck_eligible(**{**eligible, "grip_rotation": 1.1}))
        self.assertFalse(probe.recheck_eligible(**{
            **eligible, "state": {"tip_height_m": TOP + 0.009, "tilt_deg": 0.1}}))
        self.assertFalse(probe.recheck_eligible(**{
            **eligible, "state": {"tip_height_m": 0.102, "tilt_deg": 3.0}}))
        self.assertFalse(probe.recheck_eligible(
            **{**eligible, "projected_error": probe.A1_RADIAL_CLEARANCE_M}))
        self.assertFalse(probe.recheck_eligible(
            **{**eligible, "half_sweep": probe.A1_RADIAL_CLEARANCE_M}))

    def test_near_hole_move_does_not_lower(self):
        robot = FakeRobot(slip_moves=(1,), slip_translation_m=0.0012817,
                          slip_rotation_deg=0.257)
        # 6.5 mm above the plate: clearance holds, but it is not clearly suspended.
        robot.tube[:3, 3] = RACK_XYZ + SEAT + np.array([0.004470, 0.0, 0.0185])
        robot.wrist = robot.tube @ np.linalg.inv(robot.grasp)
        ops = FakeOps()
        _, _, aligned = probe.align_above_a1(
            robot, ops, lambda: (robot.rack.copy(), robot.tube.copy(),
                                 probe.rack_state(robot.rack, robot.tube, robot.seat)),
            robot.seat, robot.top)
        self.assertFalse(aligned)
        self.assertEqual(self.rows(ops, "rack_probe_grasp_recheck_"), [])
        settle = self.settle(ops, 1)
        self.assertEqual(settle["stop_reason"], "grip_slip")
        self.assertLessEqual(settle["tip_height_m"],
                             TOP + probe.REVERIFY_MIN_SUSPENSION_M)
        self.assertEqual(self.rows(ops, "rack_probe_lower_A1_segment_"), [])


class GripperHoldTests(unittest.TestCase):
    """r13/r14/r15: actively hold the same grip around the measured opening.

    r12 left the native close in velocity mode at zero position stiffness; the
    tube kept moving 1.33 mm in the wrist frame. The fix builds a bounded
    position hold from the measured opening, keeps the arm still, and requires a
    measured stable tube/wrist pair before the lateral return. r13 asked for
    `target` completion and timed out because the captured tube stalls the
    finger short of the target. r14 changes only that criterion: request
    `settled` and accept a genuine target or contact stall whose finite actual
    position lies between the commanded preload and the measured opening. r15
    admits the stalled actual within the server's own 0.002 rad position
    tolerance of the measured opening on the open side (r14 rested
    +0.00011253357 rad out), removes the signed-closing requirement, and still
    records the signed delta. A tube still swinging, a timeout that restores the
    drive, clamped/wrong-executor receipts, significant retreats, over-closing,
    non-inward targets, anomalies and missing evidence must stop the probe before
    transit, lowering or release, and never release.
    """

    def setUp(self):
        self.evidence = tempfile.TemporaryDirectory()
        self.addCleanup(self.evidence.cleanup)
        self.addCleanup(os.environ.pop, EVIDENCE_ENV, None)
        os.environ[EVIDENCE_ENV] = self.evidence.name
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def tearDown(self):
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def hold(self, ops):
        return next(row for row in ops.rows
                    if row["phase"] == "rack_probe_gripper_hold_verdict")

    def assert_stopped_before_transit(self, robot, ops):
        self.assertFalse(ops.released)
        self.assertFalse(robot.released)
        self.assertEqual([row for row in ops.rows
                          if str(row["phase"]).startswith("rack_probe_return_above_A1")], [])
        self.assertEqual([row for row in ops.rows
                          if str(row["phase"]).startswith("rack_probe_lower_A1_segment_")], [])
        # The pick grasp is still shut; the probe never reached the release.
        self.assertNotEqual(robot.gripper_position, R_OPENED[R_JOINTS.index(R_ACTUATOR)])

    def test_r13_contact_stall_receipt_is_admitted_and_continues(self):
        robot, ops = FakeRobot(), FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertTrue(row["passed"])
        self.assertIsNone(row["stop_reason"])

        index = R_JOINTS.index(R_ACTUATOR)
        span = R_OPENED[index] - R_CLOSED[index]
        measured = (R_MEASURED_RAD - R_CLOSED[index]) / span
        command = row["command"]
        self.assertEqual(command["actuator"], R_ACTUATOR)
        self.assertAlmostEqual(command["position_rad"], R_MEASURED_RAD, places=9)
        self.assertAlmostEqual(command["opening_ratio"], measured, places=9)
        # Only a bounded closing preload, never fully closed, never opening.
        self.assertLess(command["target_opening_ratio"], measured)
        self.assertGreaterEqual(command["target_opening_ratio"],
                                measured - probe.GRIPPER_HOLD_PRELOAD_RATIO - 1e-9)
        self.assertGreaterEqual(command["target_opening_ratio"],
                                probe.GRIPPER_HOLD_MIN_OPENING_RATIO)
        self.assertAlmostEqual(command["preload_rad"], 0.0091, places=9)
        self.assertAlmostEqual(command["target_position_rad"], R_TARGET_RAD, places=9)
        self.assertLess(command["target_position_rad"], command["position_rad"])

        # r14 changed only the completion criterion; every other input is r13's.
        call = robot.gripper_command
        self.assertEqual(call["arm"], "right")
        self.assertEqual(call["mode"], "position")
        self.assertEqual(call["completion"], "settled")
        self.assertIsNone(call["stall_time"])
        self.assertEqual(call["timeout"], probe.GRIPPER_HOLD_TIMEOUT_S)
        self.assertEqual(call["minimum_duration"], probe.GRIPPER_HOLD_MIN_DURATION_S)
        self.assertEqual(call["stiffness"], probe.GRIPPER_HOLD_STIFFNESS)
        self.assertEqual(call["damping"], probe.GRIPPER_HOLD_DAMPING)
        self.assertEqual(call["max_effort"], probe.GRIPPER_HOLD_MAX_EFFORT_NM)
        self.assertEqual(call["tolerance"], probe.GRIPPER_HOLD_TOLERANCE_RAD)
        self.assertAlmostEqual(call["opening_ratio"], command["target_opening_ratio"])
        self.assertGreater(probe.GRIPPER_HOLD_MAX_EFFORT_NM, 0)
        self.assertLess(probe.GRIPPER_HOLD_MAX_EFFORT_NM, 5.0)

        receipt = row["receipt"]
        self.assertTrue(receipt["success"])
        self.assertEqual(receipt["reason"], "stalled")
        self.assertFalse(receipt["settings_restored"])
        self.assertFalse(receipt["target_clamped"])
        self.assertEqual(receipt["arm"], "right")
        self.assertEqual(receipt["mode"], "position")
        self.assertEqual(receipt["actuator"], R_ACTUATOR)
        self.assertAlmostEqual(receipt["target_position"],
                               command["target_position_rad"], places=9)
        # Real r13 stalled values: the finger only closed 0.000467 rad of the
        # 0.0091 rad preload before the tube stalled it.
        self.assertAlmostEqual(receipt["actual_position"], R_ACTUAL_RAD, places=9)
        self.assertAlmostEqual(receipt["position_error"], 0.008633, places=5)
        # The measured actual lies inside the approved envelope: it moved from
        # the measured opening toward the commanded preload, never past either.
        self.assertLessEqual(receipt["target_position"], receipt["actual_position"])
        self.assertLess(receipt["actual_position"], command["position_rad"])
        # r15: the signed delta is recorded but no longer gates the hold. The
        # r13 stall closed 0.000467 rad and is admitted on its measurements.
        checked = row["receipt_check"]
        self.assertAlmostEqual(checked["closing_rad"], R_STALLED_CLOSING_RAD, places=9)
        self.assertAlmostEqual(checked["signed_delta_rad"], -R_STALLED_CLOSING_RAD, places=9)
        self.assertGreater(checked["closing_rad"], 0.0)
        self.assertEqual(checked["opening_tolerance_rad"], probe.GRIPPER_HOLD_TOLERANCE_RAD)
        self.assertAlmostEqual(checked["actual_position_rad"],
                               receipt["actual_position"], places=9)

        # The receipt alone never decides the hold: the measured tube/TCP window
        # and the later gates are still required before the lateral return.
        self.assertTrue(row["tracker"])
        self.assertTrue(row["window"]["tracked_samples"])
        self.assertGreaterEqual(row["window"]["samples"], 2)
        self.assertLessEqual(row["window"]["relative_translation_m"],
                             probe.GRIPPER_HOLD_STABILITY_TRANSLATION_M)
        self.assertLessEqual(row["window"]["relative_rotation_deg"],
                             probe.GRIPPER_HOLD_STABILITY_ROTATION_DEG)
        self.assertLessEqual(row["window"]["wrist_motion_m"],
                             probe.GRIPPER_HOLD_MAX_WRIST_MOTION_M)
        # The jaw only moved toward closure and stayed off the fully closed stop.
        self.assertLessEqual(row["opening"]["ratio_after"],
                             measured + probe.GRIPPER_HOLD_MAX_CLOSING_REGRESSION_RATIO)
        self.assertGreater(row["opening"]["ratio_after"],
                           probe.GRIPPER_HOLD_MIN_OPENING_RATIO)
        # The hold precedes the lateral return and every lowering segment.
        phases = [entry["phase"] for entry in ops.rows]
        first_lowering = next(index for index, phase in enumerate(phases)
                              if phase.startswith("rack_probe_lower_A1_segment_"))
        self.assertLess(phases.index("rack_probe_gripper_hold_verdict"), first_lowering)
        self.assertTrue(ops.released)

    def test_r14_open_side_contact_stall_is_admitted_and_continues(self):
        # r15 regression with the exact r14 numbers: the settled actual rested
        # +0.00011253357 rad on the open side of the measured opening, which r14
        # rejected as a regression before the measured window could run.
        robot = FakeRobot()
        robot.gripper_position = R14_MEASURED_RAD
        robot.gripper_hold_result = "r14_stall"
        ops = FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertTrue(row["passed"])
        self.assertIsNone(row["stop_reason"])

        command = row["command"]
        self.assertAlmostEqual(command["position_rad"], R14_MEASURED_RAD, places=9)
        self.assertAlmostEqual(command["target_position_rad"], R14_TARGET_RAD, places=9)
        self.assertAlmostEqual(command["preload_rad"], 0.0091, places=9)

        receipt = row["receipt"]
        self.assertEqual(receipt["reason"], "stalled")
        self.assertFalse(receipt["settings_restored"])
        self.assertFalse(receipt["target_clamped"])
        self.assertEqual(receipt["arm"], "right")
        self.assertEqual(receipt["mode"], "position")
        self.assertEqual(receipt["actuator"], R_ACTUATOR)
        self.assertAlmostEqual(receipt["target_position"], R14_TARGET_RAD, places=9)
        self.assertAlmostEqual(receipt["actual_position"], R14_ACTUAL_RAD, places=9)

        checked = row["receipt_check"]
        self.assertIsNotNone(checked)
        # The observed sampling spread is inside the admission tolerance, so the
        # receipt admits; only the separate measured window certifies the hold.
        self.assertLess(R14_SAMPLE_SPREAD_RAD, probe.GRIPPER_HOLD_TOLERANCE_RAD)
        self.assertAlmostEqual(checked["signed_delta_rad"], R14_SIGNED_DELTA_RAD, places=9)
        self.assertGreater(checked["signed_delta_rad"], 0.0)
        self.assertLess(checked["signed_delta_rad"], probe.GRIPPER_HOLD_TOLERANCE_RAD)
        self.assertAlmostEqual(checked["closing_rad"], -R14_SIGNED_DELTA_RAD, places=9)
        self.assertAlmostEqual(checked["actual_position_rad"], R14_ACTUAL_RAD, places=9)
        self.assertEqual(checked["opening_tolerance_rad"], probe.GRIPPER_HOLD_TOLERANCE_RAD)

        # The fix is an admission change only: the measured window and the later
        # gates still ran, and the probe went on to release.
        self.assertTrue(row["tracker"])
        self.assertTrue(row["window"]["tracked_samples"])
        self.assertGreaterEqual(row["window"]["samples"], 2)
        self.assertLessEqual(row["window"]["relative_translation_m"],
                             probe.GRIPPER_HOLD_STABILITY_TRANSLATION_M)
        self.assertNotIn("min_contact_closing_rad", row["settings"])
        self.assertEqual(row["settings"]["stall_opening_tolerance_rad"],
                         probe.GRIPPER_HOLD_TOLERANCE_RAD)
        self.assertTrue(ops.released)

    def test_stall_resting_at_measured_opening_is_admitted(self):
        # r15 removed the signed-closing requirement: a stall exactly at the
        # measured opening has no displacement to point either way and is
        # admitted to the measured window instead of rejected as frozen.
        robot = FakeRobot()
        robot.gripper_hold_result = "no_contact_stall"
        ops = FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertTrue(row["passed"])
        checked = row["receipt_check"]
        self.assertIsNotNone(checked)
        self.assertEqual(checked["signed_delta_rad"], 0.0)
        self.assertEqual(checked["closing_rad"], 0.0)
        self.assertTrue(ops.released)

    def test_non_inward_or_unplanned_preload_is_rejected(self):
        # r15 still verifies the planned value and that the plan is a genuinely
        # inward, bounded preload before any receipt is considered.
        contract = {"joint_names": list(R_JOINTS), "actuator": R_ACTUATOR,
                    "closed_positions": list(R_CLOSED), "opened_positions": list(R_OPENED)}
        positions = {name: (R_MEASURED_RAD if name == R_ACTUATOR else 0.0)
                     for name in R_JOINTS}
        command = probe.gripper_hold_command(contract, positions)

        def receipt(target, actual):
            return {"success": True, "reason": "stalled", "settings_restored": False,
                    "target_clamped": False, "arm": probe.ARM, "mode": "position",
                    "actuator": R_ACTUATOR, "target_position": target,
                    "actual_position": actual, "position_error": 0.0,
                    "elapsed_seconds": 0.0}

        # A valid resting stall at the measured opening is still admitted.
        checked, rejection = probe.hold_receipt_verdict(
            receipt(command["target_position_rad"], command["position_rad"]), command)
        self.assertIsNotNone(checked)
        self.assertIsNone(rejection)

        # A target that opens away from the measurement is non-inward.
        opened = {**command, "target_position_rad": command["position_rad"] + 0.001}
        checked, rejection = probe.hold_receipt_verdict(
            receipt(opened["target_position_rad"], command["position_rad"]), opened)
        self.assertIsNone(checked)
        self.assertEqual(rejection, "target_opened")

        # A zero preload is not a genuine inward hold.
        flat = {**command, "target_position_rad": command["position_rad"]}
        checked, rejection = probe.hold_receipt_verdict(
            receipt(flat["target_position_rad"], command["position_rad"]), flat)
        self.assertIsNone(checked)
        self.assertEqual(rejection, "preload_out_of_band")

        # A receipt that does not echo the planned target is refused first.
        checked, rejection = probe.hold_receipt_verdict(
            receipt(command["target_position_rad"] + 0.001, command["position_rad"]), command)
        self.assertIsNone(checked)
        self.assertEqual(rejection, "target_mismatch")

    def test_r14_admitted_receipt_with_later_tube_swing_stops_before_transit(self):
        # A receipt admitted at face value is not a physical pass: the measured
        # window still has to show the tube stayed in the jaws.
        robot = FakeRobot()
        robot.gripper_position = R14_MEASURED_RAD
        robot.gripper_hold_result = "r14_stall"
        robot.gripper_hold_swing_m = 0.0009
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertIsNotNone(row["receipt_check"])
        self.assertEqual(row["receipt"]["reason"], "stalled")
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "grasp_unstable")
        self.assertGreater(row["window"]["relative_translation_m"],
                           probe.GRIPPER_HOLD_STABILITY_TRANSLATION_M)
        self.assert_stopped_before_transit(robot, ops)

    def test_reached_target_receipt_is_also_admitted(self):
        robot = FakeRobot()
        robot.gripper_hold_result = "target"
        ops = FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertTrue(row["passed"])
        self.assertEqual(row["receipt"]["reason"], "target")
        self.assertFalse(row["receipt"]["settings_restored"])
        self.assertFalse(row["receipt"]["target_clamped"])
        self.assertAlmostEqual(row["receipt"]["actual_position"],
                               row["receipt"]["target_position"], places=9)
        self.assertTrue(ops.released)

    def test_stalled_receipt_with_swinging_tube_stops_before_transit(self):
        robot = FakeRobot()
        robot.gripper_hold_swing_m = 0.0009
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        # The native answer was a genuine contact stall; the measured tube still
        # swung in the jaws, so the receipt alone may not certify the hold.
        self.assertTrue(row["receipt"]["success"])
        self.assertEqual(row["receipt"]["reason"], "stalled")
        self.assertFalse(row["receipt"]["settings_restored"])
        self.assertIsNotNone(row["receipt_check"])
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "grasp_unstable")
        self.assertGreater(row["window"]["relative_translation_m"],
                           probe.GRIPPER_HOLD_STABILITY_TRANSLATION_M)
        self.assertLessEqual(row["window"]["wrist_motion_m"],
                             probe.GRIPPER_HOLD_MAX_WRIST_MOTION_M)
        self.assert_stopped_before_transit(robot, ops)

    def test_timeout_receipt_restoring_the_drive_is_never_a_hold(self):
        robot = FakeRobot()
        robot.gripper_hold_result = "timeout_restored"
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "gripper_hold_rejected")
        self.assertTrue(row["receipt"]["settings_restored"])
        self.assertEqual(row["receipt"]["reason"], "timeout")
        self.assertEqual(row["receipt_rejection"], "reason_timeout")
        self.assertIsNone(row["window"])
        self.assert_stopped_before_transit(robot, ops)

    def test_missing_or_wrong_receipt_evidence_is_never_a_hold(self):
        cases = {
            "missing_actual": "missing_position",
            "nonfinite_actual": "missing_position",
            "missing_settings_restored": "settings_restored",
            "clamped": "target_clamped",
            "wrong_arm": "wrong_arm",
            "wrong_actuator": "wrong_actuator",
            "wrong_mode": "wrong_mode",
        }
        for mode, rejection in cases.items():
            with self.subTest(mode=mode):
                robot = FakeRobot()
                robot.gripper_hold_result = mode
                ops = FakeOps()
                self.assertFalse(probe.execute_probe(robot, ops))
                row = self.hold(ops)
                self.assertFalse(row["passed"])
                self.assertEqual(row["stop_reason"], "gripper_hold_rejected")
                self.assertEqual(row["receipt_rejection"], rejection)
                self.assertIsNone(row["receipt_check"])
                self.assert_stopped_before_transit(robot, ops)

    def test_out_of_envelope_stalls_are_not_a_hold(self):
        # r15 admits only the server's 0.002 rad position tolerance around the
        # measured opening; a significant retreat or closing past the preload
        # still stops the probe before transit.
        for mode, rejection in (("opening_regressed", "opening_regressed"),
                                ("beyond_preload", "beyond_preload")):
            with self.subTest(mode=mode):
                robot = FakeRobot()
                robot.gripper_hold_result = mode
                ops = FakeOps()
                self.assertFalse(probe.execute_probe(robot, ops))
                row = self.hold(ops)
                self.assertTrue(row["receipt"]["success"])
                self.assertEqual(row["receipt"]["reason"], "stalled")
                self.assertFalse(row["passed"])
                self.assertEqual(row["stop_reason"], "gripper_hold_rejected")
                self.assertEqual(row["receipt_rejection"], rejection)
                if rejection == "opening_regressed":
                    self.assertGreater(
                        row["receipt"]["actual_position"],
                        row["command"]["position_rad"] + probe.GRIPPER_HOLD_TOLERANCE_RAD)
                else:
                    self.assertLess(row["receipt"]["actual_position"],
                                    row["command"]["target_position_rad"])
                self.assert_stopped_before_transit(robot, ops)

    def test_gripper_api_failure_is_never_a_hold(self):
        for mode in ("unavailable", "rejected"):
            with self.subTest(mode=mode):
                robot = FakeRobot()
                robot.gripper_hold_result = mode
                ops = FakeOps()
                self.assertFalse(probe.execute_probe(robot, ops))
                row = self.hold(ops)
                self.assertFalse(row["passed"])
                self.assertEqual(row["stop_reason"], "gripper_hold_rejected")
                self.assertFalse(row["receipt"]["success"])
                self.assert_stopped_before_transit(robot, ops)

    def test_drive_overshooting_the_preload_is_not_a_hold(self):
        robot = FakeRobot()
        robot.gripper_hold_result = "overclose"
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "gripper_overclosed")
        self.assertLess(row["opening"]["ratio_after"],
                        row["command"]["target_opening_ratio"]
                        - probe.GRIPPER_HOLD_MAX_CLOSING_OVERSHOOT_RATIO)
        self.assert_stopped_before_transit(robot, ops)

    def test_unavailable_contract_is_never_a_hold(self):
        robot = FakeRobot()
        robot.gripper_contract_mode = "missing"
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "gripper_hold_unavailable")
        self.assertIsNone(row["receipt"])
        self.assert_stopped_before_transit(robot, ops)

    def test_arm_moving_during_hold_stops_before_transit(self):
        robot = FakeRobot()
        robot.gripper_hold_wrist_drift_m = 0.0002
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "arm_moved_during_hold")
        # The tube kept its relation to the wrist; the wrist itself moved.
        self.assertLessEqual(row["window"]["relative_translation_m"],
                             probe.GRIPPER_HOLD_STABILITY_TRANSLATION_M)
        self.assertGreater(row["window"]["wrist_motion_m"],
                           probe.GRIPPER_HOLD_MAX_WRIST_MOTION_M)
        self.assert_stopped_before_transit(robot, ops)
        self.assertGreater(row["state_after"]["tip_height_m"], TOP + 0.004)

    def test_hold_command_builder_stays_inside_measured_grip(self):
        contract = {"joint_names": list(R_JOINTS), "actuator": R_ACTUATOR,
                    "closed_positions": list(R_CLOSED), "opened_positions": list(R_OPENED)}
        positions = {name: (R_GRIPPED_RAD if name == R_ACTUATOR else 0.0)
                     for name in R_JOINTS}
        command = probe.gripper_hold_command(contract, positions)
        index = R_JOINTS.index(R_ACTUATOR)
        span = R_OPENED[index] - R_CLOSED[index]
        self.assertLessEqual(command["target_position_rad"], command["position_rad"])
        self.assertGreaterEqual(command["target_position_rad"],
                                command["position_rad"] - span * 0.05)
        # A grip already at the fully closed stop is not extrapolated to zero.
        closed_positions = {**positions, R_ACTUATOR: R_CLOSED[index]}
        with self.assertRaises(ValueError):
            probe.gripper_hold_command(contract, closed_positions)
        # A contract without enough configured travel is rejected.
        with self.assertRaises(ValueError):
            probe.gripper_hold_command({**contract, "opened_positions": list(R_CLOSED)},
                                       positions)
        # A missing measured actuator is rejected rather than guessed.
        with self.assertRaises(ValueError):
            probe.gripper_hold_command(contract, {})


class CrossModeHoldTests(unittest.TestCase):
    """r16: one bounded real short lift for the r15 cross-mode rest shift.

    r15's receipt and measured hold window passed, but the tube-in-wrist
    transform measured live before the position command differed from the hold's
    own measured transform by 2.729 mm / 1.703 deg, almost all lateral (local
    axial -0.104 mm). That opens exactly one verification: a real 4.5 mm
    rack-axis lift through the measured FollowTrajectory where the measured wrist
    *and* tube must each rise at least 2.25 mm, and two further same-step windows
    must stay inside the usual 1 mm / 1 deg of the pre-lift steady baseline while
    clearance, uprightness and the measured opening hold. Only the measured
    pass admits the lateral return; a steady-state failure, an out-of-envelope
    shift, a wrist-only or accepted no-op lift, over-travel or axial slip keeps
    the grip shut and stops the probe before transit, lowering or release.
    """

    def setUp(self):
        self.evidence = tempfile.TemporaryDirectory()
        self.addCleanup(self.evidence.cleanup)
        self.addCleanup(os.environ.pop, EVIDENCE_ENV, None)
        os.environ[EVIDENCE_ENV] = self.evidence.name
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def tearDown(self):
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def cross_mode_robot(self, **overrides):
        params = dict(cross_mode_shift_m=R15_CROSS_MODE_LATERAL_M,
                      cross_mode_shift_deg=R15_CROSS_MODE_ROTATION_DEG,
                      cross_mode_axial_m=R15_CROSS_MODE_AXIAL_M)
        params.update(overrides)
        index = R_JOINTS.index(R_ACTUATOR)
        span = R_OPENED[index] - R_CLOSED[index]
        robot = FakeRobot(**params)
        robot.gripper_position = R_CLOSED[index] + R15_MEASURED_RATIO * span
        robot.gripper_hold_result = "r15_open_stall"
        return robot

    def hold(self, ops):
        return next(row for row in ops.rows
                    if row["phase"] == "rack_probe_gripper_hold_verdict")

    def rows(self, ops, prefix):
        return [row for row in ops.rows if str(row["phase"]).startswith(prefix)]

    def assert_stopped_before_transit(self, ops):
        self.assertFalse(ops.released)
        self.assertEqual(self.rows(ops, "rack_probe_return_above_A1"), [])
        self.assertEqual(self.rows(ops, "rack_probe_lower_A1_segment_"), [])

    def test_r15_cross_mode_shift_is_verified_by_a_real_lift_and_continues(self):
        robot, ops = self.cross_mode_robot(), FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))

        row = self.hold(ops)
        self.assertTrue(row["passed"])
        self.assertIsNone(row["stop_reason"])

        shift = row["cross_mode_shift"]
        self.assertTrue(shift["eligible"])
        self.assertAlmostEqual(shift["translation_m"],
                               R15_CROSS_MODE_TRANSLATION_M, places=6)
        self.assertAlmostEqual(shift["rotation_deg"],
                               R15_CROSS_MODE_ROTATION_DEG, places=6)
        self.assertAlmostEqual(shift["axial_m"], R15_CROSS_MODE_AXIAL_M, places=6)
        self.assertAlmostEqual(shift["lateral_m"], R15_CROSS_MODE_LATERAL_M, places=6)
        # The ordinary 1 mm / 1 deg stop is still tripped; the real lift, not a
        # relaxed gate, is what admits the lateral return.
        self.assertGreater(shift["translation_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertGreater(shift["rotation_deg"], probe.GRIP_ROTATION_LIMIT_DEG)
        self.assertLessEqual(shift["translation_m"], probe.CROSS_MODE_TRANSLATION_LIMIT_M)
        self.assertLessEqual(shift["rotation_deg"], probe.CROSS_MODE_ROTATION_LIMIT_DEG)

        cross = row["cross_mode"]
        self.assertTrue(cross["passed"])
        self.assertIsNone(cross["stop_reason"])
        self.assertTrue(cross["tracker"])
        lift = cross["lift"]
        self.assertTrue(lift["native_accepted"])
        self.assertIsNone(lift["stop_reason"])
        self.assertAlmostEqual(lift["wrist_rise_m"], probe.CROSS_MODE_LIFT_M, places=6)
        self.assertAlmostEqual(lift["tube_rise_m"], probe.CROSS_MODE_LIFT_M, places=6)
        self.assertGreaterEqual(
            lift["tube_rise_m"],
            probe.CROSS_MODE_LIFT_MIN_FRACTION * probe.CROSS_MODE_LIFT_M)
        self.assertLessEqual(lift["grip_change_translation_m"],
                             probe.CROSS_MODE_BASELINE_TRANSLATION_M)
        self.assertLessEqual(lift["grip_change_rotation_deg"],
                             probe.CROSS_MODE_BASELINE_ROTATION_DEG)

        pre = [window for window in cross["windows"] if window["stage"] == "pre_lift"]
        post = [window for window in cross["windows"] if window["stage"] == "post_lift"]
        self.assertEqual(len(pre), 2)
        self.assertEqual(len(post), 2)
        for window in pre:
            self.assertTrue(window["tracked_samples"])
            self.assertLessEqual(window["drift_translation_m"],
                                 probe.GRIPPER_HOLD_STABILITY_TRANSLATION_M)
            self.assertLessEqual(window["drift_rotation_deg"],
                                 probe.GRIPPER_HOLD_STABILITY_ROTATION_DEG)
            self.assertIsNone(window["stop_reason"])
        for window in post:
            self.assertTrue(window["tracked_samples"])
            self.assertLessEqual(window["change_translation_m"],
                                 probe.CROSS_MODE_BASELINE_TRANSLATION_M)
            self.assertLessEqual(window["change_rotation_deg"],
                                 probe.CROSS_MODE_BASELINE_ROTATION_DEG)
            self.assertGreaterEqual(
                window["wrist_rise_m"],
                probe.CROSS_MODE_LIFT_MIN_FRACTION * probe.CROSS_MODE_LIFT_M)
            self.assertGreaterEqual(
                window["tube_rise_m"],
                probe.CROSS_MODE_LIFT_MIN_FRACTION * probe.CROSS_MODE_LIFT_M)
            self.assertIsNone(window["stop_reason"])

        # Only after the measured verification does the original lateral
        # return, the 0.88 mm bore alignment and the unchanged lowering run.
        self.assertEqual(len(self.rows(ops, "rack_probe_return_above_A1_settle_")), 1)
        verdict = next(row for row in ops.rows
                       if row["phase"] == "rack_probe_lower_A1_axis_verdict")
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["stop_reason"], "depth_reached")
        self.assertTrue(ops.released)

    def test_cross_mode_steady_state_failure_keeps_the_stop(self):
        # The hold window itself is the hard prerequisite: a tube still swinging
        # is never admitted to the cross-mode verification.
        robot = self.cross_mode_robot()
        robot.gripper_hold_swing_m = 0.0009
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertFalse(row["passed"])
        self.assertEqual(row["stop_reason"], "grasp_unstable")
        self.assertGreater(row["window"]["relative_translation_m"],
                           probe.GRIPPER_HOLD_STABILITY_TRANSLATION_M)
        self.assertNotIn("cross_mode_shift", row)
        self.assertNotIn("cross_mode", row)
        self.assertEqual(self.rows(ops, "rack_probe_cross_mode_"), [])
        self.assert_stopped_before_transit(ops)

    def test_shift_outside_the_verification_envelope_stops(self):
        cases = {
            # The 3.5 mm bound only opens a verification; a larger shift has none.
            "translation": dict(cross_mode_shift_m=0.0038),
            "rotation": dict(cross_mode_shift_deg=2.2),
            # A local axial shift still inside the ordinary 1 mm stop may be
            # verified; a larger one is an outright axial slip.
            "axial": dict(cross_mode_shift_m=0.0015, cross_mode_axial_m=0.0012),
        }
        for name, overrides in cases.items():
            with self.subTest(case=name):
                robot, ops = self.cross_mode_robot(**overrides), FakeOps()
                self.assertFalse(probe.execute_probe(robot, ops))
                row = self.hold(ops)
                self.assertFalse(row["passed"])
                self.assertEqual(row["stop_reason"], "grip_slip")
                self.assertFalse(row["cross_mode_shift"]["eligible"])
                self.assertNotIn("cross_mode", row)
                self.assertEqual(self.rows(ops, "rack_probe_cross_mode_"), [])
                self.assert_stopped_before_transit(ops)

    def test_wrist_lift_without_tube_rise_is_not_a_pass(self):
        robot = self.cross_mode_robot(cross_mode_lift_mode="wrist_only")
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertFalse(row["passed"])
        cross = row["cross_mode"]
        self.assertFalse(cross["passed"])
        self.assertEqual(cross["stop_reason"], "grip_slip")
        lift = cross["lift"]
        self.assertTrue(lift["native_accepted"])
        self.assertGreaterEqual(lift["wrist_rise_m"],
                                probe.CROSS_MODE_LIFT_MIN_FRACTION * probe.CROSS_MODE_LIFT_M)
        self.assertLess(lift["tube_rise_m"],
                        probe.CROSS_MODE_LIFT_MIN_FRACTION * probe.CROSS_MODE_LIFT_M)
        self.assert_stopped_before_transit(ops)

    def test_accepted_no_op_lift_is_not_a_pass(self):
        robot = self.cross_mode_robot(cross_mode_lift_mode="noop")
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertFalse(row["passed"])
        cross = row["cross_mode"]
        self.assertEqual(cross["stop_reason"], "lift_stalled")
        lift = cross["lift"]
        # The native API accepted the segment; nothing physically moved.
        self.assertTrue(lift["native_accepted"])
        self.assertAlmostEqual(lift["wrist_rise_m"], 0.0, places=6)
        self.assertAlmostEqual(lift["tube_rise_m"], 0.0, places=6)
        self.assert_stopped_before_transit(ops)

    def test_over_travel_is_rejected(self):
        robot = self.cross_mode_robot(cross_mode_lift_mode="over")
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertFalse(row["passed"])
        cross = row["cross_mode"]
        self.assertEqual(cross["stop_reason"], "over_travel")
        lift = cross["lift"]
        self.assertGreater(lift["wrist_rise_m"], probe.CROSS_MODE_LIFT_MAX_RISE_M)
        self.assertGreater(lift["tube_rise_m"], probe.CROSS_MODE_LIFT_MAX_RISE_M)
        self.assert_stopped_before_transit(ops)

    def test_axial_slip_during_the_lift_is_rejected(self):
        # Both ends rise enough, but the tube slides 1.5 mm down the jaws: the
        # measured tube-in-wrist change, not the commanded rise, decides.
        robot = self.cross_mode_robot(cross_mode_lift_mode="axial_slip")
        ops = FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        row = self.hold(ops)
        self.assertFalse(row["passed"])
        cross = row["cross_mode"]
        self.assertEqual(cross["stop_reason"], "grip_slip")
        lift = cross["lift"]
        self.assertGreaterEqual(lift["tube_rise_m"],
                                probe.CROSS_MODE_LIFT_MIN_FRACTION * probe.CROSS_MODE_LIFT_M)
        self.assertGreater(lift["grip_change_translation_m"],
                           probe.CROSS_MODE_BASELINE_TRANSLATION_M)
        self.assert_stopped_before_transit(ops)

    def test_verification_envelope_is_admission_only(self):
        state = {"tip_height_m": TOP + 0.020, "tilt_deg": 1.373}
        eligible = dict(shift_translation=R15_CROSS_MODE_TRANSLATION_M,
                        shift_rotation=R15_CROSS_MODE_ROTATION_DEG,
                        axial=R15_CROSS_MODE_AXIAL_M, state=state, top=TOP)
        self.assertTrue(probe.cross_mode_recheck_eligible(**eligible))
        # The ordinary 1 mm / 1 deg stop still applies below the gate.
        self.assertFalse(probe.cross_mode_recheck_eligible(
            **{**eligible, "shift_translation": probe.GRIP_TRANSLATION_LIMIT_M,
               "shift_rotation": probe.GRIP_ROTATION_LIMIT_DEG}))
        # The envelope is the verification range, never a pass tolerance.
        self.assertFalse(probe.cross_mode_recheck_eligible(
            **{**eligible,
               "shift_translation": probe.CROSS_MODE_TRANSLATION_LIMIT_M + 0.0001}))
        self.assertFalse(probe.cross_mode_recheck_eligible(
            **{**eligible,
               "shift_rotation": probe.CROSS_MODE_ROTATION_LIMIT_DEG + 0.1}))
        self.assertFalse(probe.cross_mode_recheck_eligible(
            **{**eligible, "axial": probe.CROSS_MODE_AXIAL_LIMIT_M + 0.0001}))
        self.assertFalse(probe.cross_mode_recheck_eligible(
            **{**eligible, "state": {"tip_height_m": TOP + 0.009, "tilt_deg": 1.373}}))
        self.assertFalse(probe.cross_mode_recheck_eligible(
            **{**eligible, "state": {"tip_height_m": TOP + 0.020, "tilt_deg": 3.0}}))

    def test_shift_decomposition_separates_axial_from_lateral(self):
        reference = np.eye(4)
        current = np.eye(4)
        current[0, 3] = R15_CROSS_MODE_LATERAL_M
        current[2, 3] = R15_CROSS_MODE_AXIAL_M
        axial, lateral = probe.cross_mode_shift_components(reference, current)
        self.assertAlmostEqual(axial, R15_CROSS_MODE_AXIAL_M, places=9)
        self.assertAlmostEqual(lateral, R15_CROSS_MODE_LATERAL_M, places=9)


class ClearanceCorrectionTests(unittest.TestCase):
    """r17: one in-air re-centering of the r16 lowering projection loss.

    r16's first 8 mm lowering segment was natively accepted and tracked (6.931 mm
    of 8 mm), the grasp stayed within 0.432 mm / 0.0315 deg of the insertion
    baseline, the tube stayed at 0.0446 deg tilt, yet the projection rose from
    0.512 mm to 1.448 mm while the tip was still 14.03 mm above the plate. That
    exact measurement may reuse the accepted above-rack alignment once: real
    FollowTrajectory plans under a distinct phase prefix, the unchanged
    insertion grasp as a hard baseline, and the internal re-check disabled. The
    corrected axis is adopted only after a fresh measurement passes both
    0.88 mm and the original grasp; the same 8 mm segments then finish. A
    deviation inside the plate mouth, a slip, a planner rejection or a
    correction that cannot re-centre stops before lowering resumes, and the
    second identical anomaly never loops.
    """

    def setUp(self):
        self.evidence = tempfile.TemporaryDirectory()
        self.addCleanup(self.evidence.cleanup)
        self.addCleanup(os.environ.pop, EVIDENCE_ENV, None)
        os.environ[EVIDENCE_ENV] = self.evidence.name
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def tearDown(self):
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def observation(self, robot):
        return lambda: (robot.rack.copy(), robot.tube.copy(),
                        probe.rack_state(robot.rack, robot.tube, robot.seat))

    def rows(self, ops, prefix):
        return [row for row in ops.rows if str(row["phase"]).startswith(prefix)]

    def row(self, ops, phase):
        return next(row for row in ops.rows if row["phase"] == phase)

    def segments(self, ops):
        return [row for row in ops.rows
                if str(row["phase"]).startswith("rack_probe_lower_A1_segment_")
                and "stop_reason" in row]

    def verdict(self, ops):
        return self.row(ops, "rack_probe_lower_A1_axis_verdict")

    def r16_robot(self, **overrides):
        # The tube and wrist land short of the commanded endpoint by the measured
        # r16 amounts, with the measured grasp shift split between them, and the
        # tube keeps the measured 0.0446 deg tilt.
        params = dict(
            hover_height=TOP + R16_ENTRY_ABOVE_TOP_M,
            lowering_shift_moves=(1,),
            lowering_tube_offset_m=(R16_EXTRA_LATERAL_M, 0.0,
                                    probe.INSERTION_SEGMENT_M - R16_TUBE_DROP_M),
            lowering_wrist_offset_m=(R16_WRIST_LATERAL_M, 0.0,
                                     probe.INSERTION_SEGMENT_M - R16_WRIST_DROP_M),
            lowering_tube_tilt_deg=R16_TILT_DEG,
            lowering_wrist_tilt_deg=R16_TILT_DEG - R16_GRIP_ROTATION_DEG,
        )
        params.update(overrides)
        robot = FakeRobot(**params)
        robot.pick_offset = np.array([R16_PROJECTED_ENTRY_M, 0.0])
        return robot

    def test_r16_projection_loss_above_the_plate_is_recentred_once_and_completes(self):
        robot, ops = self.r16_robot(), FakeOps()
        self.assertTrue(probe.execute_probe(robot, ops))

        failed = self.segments(ops)[0]
        self.assertTrue(failed["followed"])
        self.assertEqual(failed["stop_reason"], "alignment_lost")
        self.assertAlmostEqual(failed["projected_error_m"], R16_PROJECTED_FAILED_M, places=6)
        self.assertGreaterEqual(failed["projected_error_m"], probe.A1_RADIAL_CLEARANCE_M)
        self.assertAlmostEqual(failed["tube_drop_m"], R16_TUBE_DROP_M, places=6)
        self.assertAlmostEqual(failed["wrist_drop_m"], R16_WRIST_DROP_M, places=6)
        self.assertAlmostEqual(failed["grip_translation_delta_m"],
                               R16_GRIP_TRANSLATION_M, places=6)
        self.assertLess(failed["grip_translation_delta_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertAlmostEqual(failed["grip_rotation_delta_deg"],
                               R16_GRIP_ROTATION_DEG, places=6)
        self.assertAlmostEqual(failed["tilt_deg"], R16_TILT_DEG, places=6)
        self.assertGreater(failed["tip_height_m"], TOP + probe.AIR_CORRECTION_MIN_CLEARANCE_M)
        self.assertAlmostEqual(failed["tip_height_m"] - TOP, R16_TIP_ABOVE_PLATE_M, places=5)

        decision = self.row(ops, "rack_probe_lower_A1_clearance_correction_decision")
        self.assertTrue(decision["eligible"])
        self.assertIsNone(decision["reason"])
        self.assertFalse(decision["already_corrected"])
        self.assertEqual(decision["segment"], 1)

        # The correction is the same native planning and records, under its own
        # prefix, and every move is still measured against the insertion grasp.
        settle = self.row(ops, probe.AIR_CORRECTION_PHASE + "_settle_1")
        self.assertTrue(settle["native_accepted"])
        self.assertIsNone(settle["stop_reason"])
        self.assertLess(settle["projected_error_m"], probe.A1_RADIAL_CLEARANCE_M)
        self.assertLess(settle["grip_translation_delta_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertLess(settle["baseline_grip_translation_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertGreater(settle["tip_height_m"], TOP + probe.AIR_CORRECTION_MIN_CLEARANCE_M)

        result = self.row(ops, "rack_probe_lower_A1_clearance_correction_result")
        self.assertTrue(result["passed"])
        self.assertIsNone(result["stop_reason"])
        self.assertTrue(result["native_aligned"])
        self.assertAlmostEqual(result["projected_before_m"], R16_PROJECTED_FAILED_M, places=6)
        self.assertGreaterEqual(result["projected_before_m"], probe.A1_RADIAL_CLEARANCE_M)
        self.assertLess(result["projected_after_m"], probe.A1_RADIAL_CLEARANCE_M)
        self.assertLessEqual(result["descent_m"], probe.AIR_CORRECTION_MAX_EXTRA_DROP_M)
        self.assertLess(result["grip_translation_after_m"], probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertLess(result["grip_rotation_after_deg"], probe.GRIP_ROTATION_LIMIT_DEG)
        self.assertLess(result["tip_height_after_m"], result["tip_height_before_m"] + 1e-6)
        self.assertAlmostEqual(result["tip_height_after_m"], result["tip_height_before_m"], places=4)

        # Exactly one correction, then the unchanged 8 mm segments finish.
        self.assertEqual(
            len(self.rows(ops, "rack_probe_lower_A1_clearance_correction_decision")), 1)
        rest = self.segments(ops)[1:]
        self.assertGreaterEqual(len(rest), 2)
        for row in rest:
            self.assertIsNone(row["stop_reason"])
        verdict = self.verdict(ops)
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["stop_reason"], "depth_reached")
        self.assertTrue(verdict["correction_used"])
        self.assertTrue(verdict["clearance_correction"]["passed"])
        self.assertEqual(verdict["segments"], 4)
        self.assertTrue(verdict["retime_channel_ok"])
        self.assertTrue(ops.released)

    def test_same_deviation_inside_the_plate_mouth_is_not_corrected(self):
        robot = FakeRobot(
            lowering_shift_moves=(1,),
            lowering_tube_offset_m=(R16_EXTRA_LATERAL_M, 0.0,
                                    probe.INSERTION_SEGMENT_M - R16_TUBE_DROP_M),
            lowering_wrist_offset_m=(R16_WRIST_LATERAL_M, 0.0,
                                     probe.INSERTION_SEGMENT_M - R16_WRIST_DROP_M),
            lowering_tube_tilt_deg=R16_TILT_DEG,
            lowering_wrist_tilt_deg=R16_TILT_DEG - R16_GRIP_ROTATION_DEG)
        # Only 20 mm above the seat: the same measured drop leaves the tip
        # inside the plate mouth when the projection is lost.
        robot.tube[:3, 3] = RACK_XYZ + SEAT + np.array([R16_PROJECTED_ENTRY_M, 0.0, 0.020])
        robot.wrist = robot.tube @ np.linalg.inv(robot.grasp)
        ops = FakeOps()
        placed, summary = probe.lower_along_a1_axis(
            robot, ops, self.observation(robot), robot.seat, robot.top)
        self.assertFalse(placed)
        self.assertEqual(summary["stop_reason"], "alignment_lost")
        self.assertFalse(summary["correction_used"])
        self.assertIsNone(summary["clearance_correction"])
        self.assertEqual(summary["segments"], 1)

        decision = self.row(ops, "rack_probe_lower_A1_clearance_correction_decision")
        self.assertFalse(decision["eligible"])
        self.assertEqual(decision["reason"], "inside_plate_mouth")
        self.assertLessEqual(decision["tip_height_m"],
                             TOP + probe.AIR_CORRECTION_MIN_CLEARANCE_M)
        self.assertAlmostEqual(decision["projected_error_m"],
                               R16_PROJECTED_FAILED_M, places=6)
        self.assertEqual(self.rows(ops, probe.AIR_CORRECTION_PHASE), [])
        self.assertEqual(self.rows(ops, "rack_probe_lower_A1_clearance_correction_result"), [])
        self.assertEqual(len(self.segments(ops)), 1)
        self.assertFalse(ops.released)

    def test_correction_planner_rejection_stops_before_lowering_resumes(self):
        robot, ops = self.r16_robot(alignment_mode="reject"), FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        stop = self.row(ops, probe.AIR_CORRECTION_PHASE + "_stop_1")
        self.assertFalse(stop["native_accepted"])
        self.assertEqual(stop["stop_reason"], "follow_rejected")
        result = self.row(ops, "rack_probe_lower_A1_clearance_correction_result")
        self.assertFalse(result["passed"])
        self.assertEqual(result["stop_reason"], "follow_rejected")
        self.assertFalse(result["native_aligned"])
        verdict = self.verdict(ops)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["stop_reason"], "follow_rejected")
        self.assertEqual(len(self.segments(ops)), 1)
        self.assertFalse(ops.released)

    def test_correction_grasp_slip_stops_before_lowering_resumes(self):
        robot, ops = self.r16_robot(alignment_slip_m=0.0015), FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        settle = self.row(ops, probe.AIR_CORRECTION_PHASE + "_settle_1")
        self.assertEqual(settle["stop_reason"], "grip_slip")
        self.assertGreater(settle["grip_translation_delta_m"],
                           probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertGreater(settle["baseline_grip_translation_m"],
                           probe.GRIP_TRANSLATION_LIMIT_M)
        # The re-check that would adopt a new grasp reference never runs here.
        self.assertEqual(self.rows(ops, "rack_probe_grasp_recheck_"), [])
        result = self.row(ops, "rack_probe_lower_A1_clearance_correction_result")
        self.assertFalse(result["passed"])
        self.assertEqual(result["stop_reason"], "grip_slip")
        self.assertGreater(result["grip_translation_after_m"],
                           probe.GRIP_TRANSLATION_LIMIT_M)
        self.assertEqual(len(self.segments(ops)), 1)
        self.assertFalse(ops.released)

    def test_correction_that_cannot_recentre_stops_before_lowering_resumes(self):
        robot, ops = self.r16_robot(alignment_mode="noop"), FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        result = self.row(ops, "rack_probe_lower_A1_clearance_correction_result")
        self.assertFalse(result["passed"])
        self.assertFalse(result["native_aligned"])
        self.assertEqual(result["stop_reason"], "alignment_not_recovered")
        self.assertGreaterEqual(result["projected_after_m"], probe.A1_RADIAL_CLEARANCE_M)
        follow = [row for row in self.rows(ops, probe.AIR_CORRECTION_PHASE)
                  if row["phase"] in {f"{probe.AIR_CORRECTION_PHASE}_{n}"
                                      for n in range(1, 6)}]
        self.assertEqual(len(follow), 4)  # bounded attempts, then the stop
        self.assertEqual(len(self.segments(ops)), 1)
        self.assertFalse(ops.released)

    def test_second_identical_deviation_does_not_loop(self):
        robot, ops = self.r16_robot(lowering_shift_moves=(1, 2)), FakeOps()
        self.assertFalse(probe.execute_probe(robot, ops))
        decisions = self.rows(ops, "rack_probe_lower_A1_clearance_correction_decision")
        self.assertEqual(len(decisions), 2)
        self.assertTrue(decisions[0]["eligible"])
        self.assertFalse(decisions[1]["eligible"])
        self.assertTrue(decisions[1]["already_corrected"])
        self.assertEqual(decisions[1]["reason"], "already_corrected")
        self.assertEqual(self.segments(ops)[1]["stop_reason"], "alignment_lost")
        self.assertEqual(
            len(self.rows(ops, "rack_probe_lower_A1_clearance_correction_result")), 1)
        verdict = self.verdict(ops)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["stop_reason"], "alignment_lost")
        self.assertTrue(verdict["correction_used"])
        self.assertEqual(verdict["segments"], 2)
        self.assertFalse(ops.released)

    def test_correction_envelope_is_admission_only(self):
        eligible = dict(followed=True, commanded_drop=0.008, wrist_drop=R16_WRIST_DROP_M,
                        tube_drop=R16_TUBE_DROP_M,
                        grip_translation=R16_GRIP_TRANSLATION_M,
                        grip_rotation=R16_GRIP_ROTATION_DEG, tilt_deg=R16_TILT_DEG,
                        tip_height_m=TOP + R16_TIP_ABOVE_PLATE_M, top=TOP)
        self.assertEqual(probe.clearance_correction_eligible(**eligible), (True, None))
        # The ordinary 1 mm / 1 deg, clearance, tracking and commanded descent
        # gates are unchanged; the envelope only admits the one correction.
        cases = {
            "followed": ({"followed": False}, "follow_rejected"),
            "tracking": ({"tube_drop": 0.002}, "no_controlled_progress"),
            "translation": ({"grip_translation": probe.GRIP_TRANSLATION_LIMIT_M + 1e-5},
                            "grip_slip"),
            "rotation": ({"grip_rotation": probe.GRIP_ROTATION_LIMIT_DEG + 0.1}, "grip_slip"),
            "posture": ({"tilt_deg": probe.ALIGNMENT_TILT_LIMIT_DEG}, "posture_lost"),
            "mouth": ({"tip_height_m": TOP + probe.AIR_CORRECTION_MIN_CLEARANCE_M},
                      "inside_plate_mouth"),
            "descent": ({"tube_drop": 0.008 + probe.AIR_CORRECTION_MAX_EXTRA_DROP_M + 1e-5},
                        "unexpected_descent"),
        }
        for name, (overrides, reason) in cases.items():
            with self.subTest(case=name):
                passed, refusal = probe.clearance_correction_eligible(
                    **{**eligible, **overrides})
                self.assertFalse(passed)
                self.assertEqual(refusal, reason)
        passed, refusal = probe.clearance_correction_eligible(
            **{**eligible, "tip_height_m": float("nan")})
        self.assertFalse(passed)
        self.assertEqual(refusal, "insufficient_evidence")


class RetimeGateTests(unittest.TestCase):
    def setUp(self):
        self.evidence = tempfile.TemporaryDirectory()
        self.addCleanup(self.evidence.cleanup)
        self.addCleanup(os.environ.pop, EVIDENCE_ENV, None)
        self.addCleanup(os.environ.pop, hooks.PROBE_RETIME_ENV, None)
        os.environ[EVIDENCE_ENV] = self.evidence.name
        os.environ.pop(hooks.PROBE_RETIME_ENV, None)

    def write_flag(self, value):
        (Path(self.evidence.name) / hooks.PROBE_RETIME_FLAG).write_text(
            json.dumps({"step_rad": value}), encoding="utf-8")

    def test_unset_target_leaves_other_tasks_unchanged(self):
        self.assertEqual(hooks.probe_retime_step(), 0.0)
        self.assertEqual(hooks.probe_retime_factor(0.01377, 0.0), 1.0)

    def test_evidence_flag_arms_the_probe_plan(self):
        self.write_flag(0.004)
        self.assertEqual(hooks.probe_retime_step(), 0.004)
        self.assertEqual(hooks.probe_retime_factor(0.01377, 0.004), 4.0)
        self.assertEqual(hooks.probe_retime_factor(0.003, 0.004), 1.0)

    def test_environment_fallback_is_supported(self):
        os.environ[hooks.PROBE_RETIME_ENV] = "0.004"
        self.assertEqual(hooks.probe_retime_step(), 0.004)

    def test_flag_takes_precedence_over_environment(self):
        os.environ[hooks.PROBE_RETIME_ENV] = "0.010"
        self.write_flag(0.004)
        self.assertEqual(hooks.probe_retime_step(), 0.004)

    def test_retime_factor_is_capped(self):
        self.assertEqual(hooks.probe_retime_factor(0.18, 0.001), hooks.PROBE_RETIME_MAX_FACTOR)

    def test_invalid_probe_target_is_rejected(self):
        for value in (-1, 0.5, "not-a-number"):
            self.write_flag(value)
            with self.assertRaises(ValueError):
                hooks.probe_retime_step()
        (Path(self.evidence.name) / hooks.PROBE_RETIME_FLAG).unlink()
        with patch.dict(os.environ, {hooks.PROBE_RETIME_ENV: "-1"}):
            with self.assertRaises(ValueError):
                hooks.probe_retime_step()


class _TorchPlan:
    """Minimal JointState surface used by CuroboMotion._resample_cmd_plan."""

    def __init__(self, position, joint_names):
        self.position = position
        self.velocity = None
        self.acceleration = None
        self.jerk = None
        self.joint_names = list(joint_names)


class _NativeResampler:
    """Offline mirror of the server CuroboMotion._resample_cmd_plan.

    The server implementation is fixed and read-only; this stub reproduces its
    align_corners linear interpolation and derivative scaling so the new
    measured-start orchestration runs through the same resampling semantics.
    """

    def __init__(self):
        self.factors = []
        self.inputs = []

    def _resample_cmd_plan(self, cmd_plan, factor):
        import torch

        if abs(factor - 1.0) < 1e-6 or factor <= 0:
            return cmd_plan
        self.factors.append(factor)
        self.inputs.append(cmd_plan.position.detach().clone())
        pos = cmd_plan.position
        T = pos.shape[0]
        new_T = max(2, int(round(T * factor)))

        def _interp(t, scale=1.0):
            return (
                torch.nn.functional.interpolate(
                    t.T.unsqueeze(0).float(),
                    size=new_T,
                    mode="linear",
                    align_corners=True,
                ).squeeze(0).T.to(t.dtype)
                * scale
            )

        cmd_plan.position = _interp(pos)
        f = float(factor)
        for field, scale in (("velocity", 1.0 / f),
                             ("acceleration", 1.0 / (f * f)),
                             ("jerk", 1.0 / (f * f * f))):
            value = getattr(cmd_plan, field, None)
            if value is not None:
                setattr(cmd_plan, field, _interp(value, scale=scale))
        return cmd_plan


class ProbeRetimeFromMeasuredTests(unittest.TestCase):
    """r17: the probe slowdown must include the live start, not only plan points.

    The native resampler starts at the plan's first waypoint, so a measured ->
    first-waypoint step (r17: 0.006707906723022461 rad) survived every factor.
    The new implementation prepends the name-mapped measured pose before the
    native retime, so the first dispatched command is interpolated as well.
    """

    measured_names = ["idx00_base", "idx66_arm_r_joint6", "idx67_arm_r_joint7"]
    measured = np.array([0.123, -0.5, -0.2])
    plan_names = ["idx67_arm_r_joint7", "idx66_arm_r_joint6"]  # plan order on purpose

    @classmethod
    def measured_in_plan_order(cls):
        return np.array([cls.measured[2], cls.measured[1]])

    @classmethod
    def make_plan(cls, q6, q7):
        import torch

        positions = np.stack([np.asarray(q7), np.asarray(q6)], axis=1)
        return _TorchPlan(torch.tensor(positions, dtype=torch.float64),
                          list(cls.plan_names))

    def dispatched_steps(self, positions):
        return np.abs(np.diff(np.vstack([self.measured_in_plan_order(), positions]), axis=0))

    def test_measured_start_joins_the_probe_slowdown(self):
        d = 0.006707906723022461
        q6 = np.array([-0.498, -0.488, -0.478, -0.468, -0.458])
        q7 = -0.2 + d + 0.010 * np.arange(5)

        # r17 failure reproduced with the native retime alone: the interior
        # 0.010 rad step is slowed, but measured -> first waypoint is untouched.
        native_only = self.make_plan(q6, q7)
        native_step = hooks.largest_arm_joint_step(
            self.plan_names, native_only.position.detach().numpy(),
            self.measured_names, self.measured)["step_rad"]
        native_motion = _NativeResampler()
        native_motion._resample_cmd_plan(
            native_only, hooks.probe_retime_factor(native_step, 0.004))
        native_witness = hooks.largest_arm_joint_step(
            self.plan_names, native_only.position.detach().numpy(),
            self.measured_names, self.measured)
        self.assertEqual(native_witness["waypoint"], 0)
        self.assertEqual(native_witness["joint"], "idx67_arm_r_joint7")
        self.assertAlmostEqual(native_witness["step_rad"], d, places=6)
        self.assertFalse(native_witness["step_rad"] <= 0.004 + 1e-6)

        # New implementation: the live start is mapped by joint name into the
        # plan's order, prepended, and retimed together with the plan.
        motion = _NativeResampler()
        retimed, factor, witness = hooks.probe_retimed_plan(
            motion, self.make_plan(q6, q7), self.measured_names, self.measured, 0.004)
        positions = retimed.position.detach().numpy()
        self.assertEqual(factor, 3.0)
        np.testing.assert_allclose(motion.inputs[0][0].numpy(),
                                   self.measured_in_plan_order(), atol=1e-12)
        np.testing.assert_allclose(positions[0], self.measured_in_plan_order(), atol=1e-9)
        np.testing.assert_allclose(positions[-1], np.stack([q7, q6], axis=1)[-1], atol=1e-6)
        self.assertLessEqual(witness["step_rad"], 0.004 + 1e-6)
        # Every dispatched command step, including the first, meets the target.
        self.assertLessEqual(self.dispatched_steps(positions).max(), 0.004 + 1e-6)
        self.assertTrue(hooks.g2_coupled_wrist_mask(self.plan_names, positions).all())

    def test_only_the_first_step_violating_is_still_retimed(self):
        # Interior steps already meet 0.004 rad; only measured -> first is large.
        d = 0.006707906723022461
        q6 = np.array([-0.5, -0.5, -0.5, -0.5, -0.5])
        q7 = -0.2 + d + 0.003 * np.arange(5)

        motion = _NativeResampler()
        retimed, factor, witness = hooks.probe_retimed_plan(
            motion, self.make_plan(q6, q7), self.measured_names, self.measured, 0.004)
        positions = retimed.position.detach().numpy()
        self.assertEqual(factor, 2.0)
        self.assertLessEqual(self.dispatched_steps(positions).max(), 0.004 + 1e-6)
        self.assertLessEqual(witness["step_rad"], 0.004 + 1e-6)
        np.testing.assert_allclose(positions[-1], np.stack([q7, q6], axis=1)[-1], atol=1e-6)

    def test_factor_cap_never_relaxes_the_probe_target(self):
        # A single 0.17 rad step needs factor 43; the native cap stops at 12.
        q6 = np.array([-0.5, -0.45, -0.4, -0.35, -0.18])
        q7 = np.full(5, -0.2 + 0.006707906723022461)

        motion = _NativeResampler()
        retimed, factor, witness = hooks.probe_retimed_plan(
            motion, self.make_plan(q6, q7), self.measured_names, self.measured, 0.004)
        positions = retimed.position.detach().numpy()
        self.assertEqual(factor, hooks.PROBE_RETIME_MAX_FACTOR)
        self.assertGreater(witness["step_rad"], 0.004 + 1e-6)
        self.assertLessEqual(witness["step_rad"], hooks.MAX_LOCAL_ARM_JOINT_STEP_RAD)
        np.testing.assert_allclose(positions[-1], np.stack([q7, q6], axis=1)[-1], atol=1e-6)

    def test_real_coupled_wrist_violation_is_not_hidden_by_retime(self):
        # The endpoint sum |q6| + |q7| = 2.6 rad violates the 1.92 rad limit.
        q6 = np.array([-0.52, -0.72, -1.0, -1.26, -1.5])
        q7 = -0.2 + np.array([0.006707906723022461, 0.1, 0.3, 0.6, 1.3])

        motion = _NativeResampler()
        retimed, _, _ = hooks.probe_retimed_plan(
            motion, self.make_plan(q6, q7), self.measured_names, self.measured, 0.004)
        positions = retimed.position.detach().numpy()
        self.assertFalse(hooks.g2_coupled_wrist_mask(self.plan_names, positions).all())
        self.assertAlmostEqual(float(np.abs(positions[-1]).sum()), 2.6, places=6)


class ExactLineFlagTests(unittest.TestCase):
    """r19: the FK-exact mode is armed only by the probe's lowering marker."""

    def setUp(self):
        self.evidence = tempfile.TemporaryDirectory()
        self.addCleanup(self.evidence.cleanup)
        self.addCleanup(os.environ.pop, EVIDENCE_ENV, None)
        os.environ[EVIDENCE_ENV] = self.evidence.name
        self.path = Path(self.evidence.name) / hooks.PROBE_EXACT_LINE_FLAG

    def write(self, payload):
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    def test_unset_marker_leaves_other_tasks_unchanged(self):
        self.assertIsNone(hooks.probe_exact_line_target())

    def test_marker_requires_the_probe_lowering_phase_and_enable(self):
        self.write({"enabled": True, "phase": "xpr204e_release"})
        self.assertIsNone(hooks.probe_exact_line_target())
        self.write({"enabled": False, "phase": hooks.PROBE_EXACT_LINE_PHASE})
        self.assertIsNone(hooks.probe_exact_line_target())
        self.write({"enabled": True, "phase": hooks.PROBE_EXACT_LINE_PHASE})
        config = hooks.probe_exact_line_target()
        self.assertEqual(config["position_tolerance_m"],
                         hooks.PROBE_EXACT_LINE_DEFAULT_POSITION_TOL_M)
        self.assertEqual(config["orientation_tolerance_rad"],
                         hooks.PROBE_EXACT_LINE_DEFAULT_ORIENTATION_TOL_RAD)

    def test_invalid_tolerance_is_rejected_instead_of_silently_relaxed(self):
        for payload in (
            {"enabled": True, "phase": hooks.PROBE_EXACT_LINE_PHASE,
             "position_tolerance_m": 0.02},
            {"enabled": True, "phase": hooks.PROBE_EXACT_LINE_PHASE,
             "orientation_tolerance_rad": -1},
            {"enabled": True, "phase": hooks.PROBE_EXACT_LINE_PHASE,
             "position_tolerance_m": "not-a-number"},
        ):
            self.write(payload)
            with self.assertRaises(ValueError):
                hooks.probe_exact_line_target()

    def test_probe_arms_and_disarms_the_narrow_marker(self):
        target = probe.arm_exact_line(0.00025, 0.002)
        payload = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(payload["phase"], hooks.PROBE_EXACT_LINE_PHASE)
        self.assertEqual(payload["position_tolerance_m"], 0.00025)
        self.assertEqual(hooks.probe_exact_line_target()["position_tolerance_m"], 0.00025)
        probe.disarm_exact_line(target)
        self.assertFalse(target.exists())
        self.assertIsNone(hooks.probe_exact_line_target())

    def test_plan_channel_counts_only_the_lowering_phase(self):
        journal = Path(self.evidence.name) / "probe-exact-line.jsonl"
        lines = [
            {"stage": "plan", "phase": hooks.PROBE_EXACT_LINE_PHASE, "plan": {}},
            {"stage": "plan", "phase": "other", "plan": {}},
            {"stage": "ik", "phase": hooks.PROBE_EXACT_LINE_PHASE},
            {"stage": "plan", "phase": hooks.PROBE_EXACT_LINE_PHASE, "plan": {}},
        ]
        journal.write_text("\n".join(json.dumps(row) for row in lines) + "\n",
                           encoding="utf-8")
        self.assertEqual(probe.exact_line_plans_seen(journal, 0), 2)
        records = probe.exact_line_plan_records(journal, 0)
        self.assertEqual(len(records), 2)
        self.assertEqual(len(probe.exact_line_plan_summary(records)), 2)
        json.dumps(probe.exact_line_plan_summary(records))

    def test_tool_and_arm_spellings(self):
        self.assertTrue(hooks.exact_line_arm_side("right"))
        self.assertFalse(hooks.exact_line_arm_side("left"))
        self.assertTrue(hooks.exact_line_arm_side(True))
        self.assertIsNone(hooks.exact_line_arm_side(None))
        planner = type("Planner", (), {
            "tool_frames": ["gripper_l_center_link", "gripper_r_center_link"]})()
        motion = type("Motion", (), {"planner": planner, "_active_is_right": True})()
        self.assertEqual(hooks.exact_line_tool(motion, "right")[0],
                         "gripper_r_center_link")
        self.assertEqual(hooks.exact_line_tool(motion, "left")[0],
                         "gripper_l_center_link")
        unknown = type("Motion", (), {"planner": planner})()
        self.assertEqual(hooks.exact_line_tool(unknown, None)[0],
                         "gripper_r_center_link")


class ExactLineSelectionTests(unittest.TestCase):
    """r18 regression: native 'success' at 5 mm must not be dispatched off-line.

    r18 requested a straight 8 mm TCP lowering and dispatched a joint plan whose
    own FK was ~0.994 mm lateral and 0.928 mm short on the first segment (and
    ~0.889 mm / 0.874 mm on the second), although every native IK answer was
    accepted. The fix scores the continuous candidates by their own FK and, when
    none reaches the tight tolerance, gives the native solver one bounded retry
    under that tolerance. No threshold is relaxed.
    """

    names = ["idx61_arm_r_joint1", "idx64_arm_r_joint4", "idx66_arm_r_joint6"]
    tool = "gripper_r_center_link"
    config = {"position_tolerance_m": 0.0003, "orientation_tolerance_rad": 0.003}
    start = np.array([0.30, -0.20, 0.75])
    end = start + np.array([0.0, 0.0, -0.008])
    # r18's measured first-segment issue vector.
    bias = np.array([0.000994, 0.000066, 0.000928])

    @classmethod
    def goal(cls, target):
        from types import SimpleNamespace
        return SimpleNamespace(tool_poses={cls.tool: SimpleNamespace(
            position=np.asarray(target, dtype=float)[None],
            quaternion=np.array([[1.0, 0.0, 0.0, 0.0]]))})

    @classmethod
    def result(cls, seeds, success=None):
        from types import SimpleNamespace
        positions = np.zeros((1, seeds, len(cls.names)))
        positions[0, :, 0] = np.arange(seeds)
        success = np.ones((1, seeds), dtype=bool) if success is None else success
        return SimpleNamespace(
            solution=positions, success=success,
            js_solution=SimpleNamespace(joint_names=list(cls.names)))

    def test_native_goal_selects_the_active_link(self):
        from types import SimpleNamespace

        other_tool = 'gripper_l_center_link'
        wanted = np.tile(self.start, (10, 1))
        passive = wanted + 1.0
        quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (10, 1))
        positions = np.stack([passive, wanted], axis=1)[:, None, :, None, :]
        goal = SimpleNamespace(
            tool_frames=[other_tool, self.tool], horizon=1, num_goalset=1,
            position=positions,
            get_link_pose=lambda name: SimpleNamespace(
                position=positions[:, 0, [other_tool, self.tool].index(name), 0, :],
                quaternion=quaternions))
        position, quaternion = hooks.goal_tool_target(goal, self.tool)
        np.testing.assert_array_equal(position, wanted)
        np.testing.assert_array_equal(quaternion, quaternions)
        self.assertEqual(hooks.goal_tool_target(goal, 'unknown'), (None, None))

    def test_native_near_miss_is_not_exact(self):
        target = self.start
        candidates = self.result(10)

        def fk(names, positions):
            rows = np.tile(target + self.bias, (len(positions), 1))
            return rows, np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1))

        selection = hooks.exact_line_selection(
            None, None, candidates, self.goal(target), self.tool, self.config, fk=fk)
        self.assertEqual(selection["failure"] if "failure" in selection else None, None)
        self.assertFalse(bool(selection["complete"].all()))
        best = int(selection["best"][0])
        self.assertAlmostEqual(float(selection["position_error"][0, best]),
                               float(np.linalg.norm(self.bias)), places=9)
        self.assertGreater(float(selection["position_error"][0, best]),
                           self.config["position_tolerance_m"])

    def test_bounded_retry_selects_the_fk_exact_candidate(self):
        target = self.start
        candidates = self.result(10)
        exact_seed = 7

        def fk(names, positions):
            seeds = positions[:, 0].astype(int)
            rows = np.tile(target + self.bias, (len(positions), 1))
            rows[seeds == exact_seed] = target + np.array([0.00004, 0.0, 0.00002])
            return rows, np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1))

        selection = hooks.exact_line_selection(
            None, None, candidates, self.goal(target), self.tool, self.config, fk=fk)
        self.assertTrue(bool(selection["complete"].all()))
        self.assertEqual(int(selection["best"][0]), exact_seed)
        self.assertLessEqual(float(selection["position_error"][0, exact_seed]),
                             self.config["position_tolerance_m"])

    def test_exact_tolerance_still_prefers_the_local_branch(self):
        from types import SimpleNamespace
        target = self.start
        positions = np.zeros((1, 3, len(self.names)))
        positions[0, 0, 0] = 0.01   # near the live state
        positions[0, 1, 0] = 0.50   # equally exact but a far branch
        positions[0, 2, 0] = 0.02
        candidates = SimpleNamespace(
            solution=positions, success=np.ones((1, 3), dtype=bool),
            js_solution=SimpleNamespace(joint_names=list(self.names)))
        errors = np.array([[0.00025, 0.0, 0.0],
                           [0.00005, 0.0, 0.0],
                           [0.00040, 0.0, 0.0]])

        def fk(names, flat):
            return target + errors[:len(flat)], np.tile(
                [1.0, 0.0, 0.0, 0.0], (len(flat), 1))

        selection = hooks.exact_line_selection(
            None, None, candidates, self.goal(target), self.tool, self.config,
            fk=fk, current=SimpleNamespace(position=np.zeros((1, len(self.names)))))
        self.assertTrue(bool(selection["complete"].all()))
        # Branch 1 is 0.2 mm more exact but 0.49 rad farther from the live state;
        # both meet the 0.3 mm tolerance, so the continuous local branch wins.
        self.assertEqual(int(selection["best"][0]), 0)

    def test_incomplete_row_never_reports_an_accepted_candidate(self):
        valid = np.ones((1, 6), dtype=bool)
        position = np.full((1, 6), 0.0004)
        orientation = np.zeros((1, 6))
        orientation[0, 0] = 0.01  # The smallest position error misses orientation.
        best, complete, accepted = hooks.select_exact_candidates(
            valid, position, orientation, self.config)
        self.assertFalse(bool(complete[0]))
        self.assertFalse(bool(accepted[0, int(best[0])]))
        self.assertFalse(bool(accepted.any()))

    def test_plan_witness_catches_an_off_line_native_plan(self):
        from types import SimpleNamespace
        count = 9
        parameters = np.linspace(0.0, 1.0, count)
        plan = SimpleNamespace(position=np.zeros((count, len(self.names))),
                               joint_names=list(self.names))
        targets = [
            {"position": self.start.tolist(), "quaternion": [1.0, 0.0, 0.0, 0.0]},
            {"position": self.end.tolist(), "quaternion": [1.0, 0.0, 0.0, 0.0]},
        ]
        line = self.start + parameters[:, None] * (self.end - self.start)

        def exact_fk(names, positions):
            return line, np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1))

        good = hooks.exact_line_plan_witness(
            None, plan, self.tool, targets, self.config, fk=exact_fk)
        self.assertTrue(good["passed"])
        json.dumps(good)  # The plan record must be directly journalable.
        self.assertLessEqual(good["max_lateral_m"], self.config["position_tolerance_m"])
        self.assertLessEqual(good["endpoint_position_error_m"],
                             self.config["position_tolerance_m"])

        def r18_fk(names, positions):
            return line + self.bias, np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1))

        bad = hooks.exact_line_plan_witness(
            None, plan, self.tool, targets, self.config, fk=r18_fk)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["reason"], "exact_line_plan_off_target")
        self.assertGreater(bad["max_lateral_m"], self.config["position_tolerance_m"])
        self.assertGreater(bad["endpoint_position_error_m"],
                           self.config["position_tolerance_m"])

    def test_one_bounded_tight_tolerance_retry_is_actually_given_to_the_solver(self):
        from types import SimpleNamespace
        import torch

        names = list(self.names)
        target = self.start
        # The native answer is accepted at the 5 mm solver tolerance but misses.
        initial = self.result(4)
        initial.solution = initial.solution + 100.0
        config = SimpleNamespace(num_seeds=4, use_lm_seed=True, exit_early=True,
                                 position_tolerance=0.005, orientation_tolerance=0.05)
        solver = SimpleNamespace(config=config, joint_names=names)
        exact_seed = 2
        calls = []

        def fk(_, positions):
            markers = positions[:, 0].astype(int)
            rows = np.tile(target + self.bias, (len(markers), 1))
            rows[markers == 200 + exact_seed] = target + np.array([0.00002, 0.0, 0.0])
            return rows, np.tile([1.0, 0.0, 0.0, 0.0], (len(markers), 1))

        def solve(goal, *, seed_config=None, **options):
            calls.append((seed_config, config.position_tolerance,
                          config.orientation_tolerance))
            retry = self.result(4)
            retry.solution = retry.solution + 200.0
            return retry

        options = {'current_state': SimpleNamespace(
            position=torch.zeros((1, len(names)))), 'return_seeds': 10}
        with patch.object(hooks, "collapse_selected_candidate",
                          side_effect=lambda result, selection: result):
            outcome = hooks.enforce_exact_line(
                None, solver, solve, (self.goal(target),), options, initial,
                self.tool, self.config, 3, allow_retry=True, fk=fk)

        self.assertTrue(outcome["retry_used"])
        self.assertEqual(len(calls), 1)
        # The retry really ran under the tight tolerance, then the native
        # config was restored; the caller's options were not mutated.
        self.assertEqual(calls[0][1], self.config["position_tolerance_m"])
        self.assertEqual(calls[0][2], self.config["orientation_tolerance_rad"])
        self.assertEqual(outcome["retry_settings"], {
            "position_tolerance": self.config["position_tolerance_m"],
            "orientation_tolerance": self.config["orientation_tolerance_rad"]})
        self.assertEqual(outcome["retry_cause"]["reason"], "candidate_off_target")
        self.assertAlmostEqual(outcome["retry_cause"]["best_position_error_m"],
                               float(np.linalg.norm(self.bias)), places=9)
        self.assertEqual(config.position_tolerance, 0.005)
        self.assertEqual(config.orientation_tolerance, 0.05)
        self.assertTrue(config.use_lm_seed)
        self.assertTrue(config.exit_early)
        self.assertEqual(set(options), {"current_state", "return_seeds"})
        self.assertTrue(bool(outcome["selection"]["complete"].all()))
        self.assertEqual(int(outcome["selection"]["best"][0]), exact_seed)
        self.assertEqual(outcome["failures"], [])

    def test_retry_is_not_repeated_once_the_bound_is_spent(self):
        target = self.start
        initial = self.result(4)

        def fk(_, positions):
            rows = np.tile(target + self.bias, (len(positions), 1))
            return rows, np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1))

        def solve(*args, **kwargs):
            raise AssertionError("no retry was allowed")

        from types import SimpleNamespace
        options = {'current_state': SimpleNamespace(position=None), 'return_seeds': 10}
        with patch.object(hooks, "solve_from_local_joint_seed") as seeded:
            outcome = hooks.enforce_exact_line(
                None, SimpleNamespace(config=SimpleNamespace()), solve,
                (self.goal(target),), options, initial, self.tool, self.config,
                5, allow_retry=False, fk=fk)
        seeded.assert_not_called()
        self.assertFalse(outcome["retry_used"])
        self.assertEqual(outcome["selection"]["complete"].tolist(), [False])
        self.assertEqual(outcome["failures"][0]["reason"], "exact_candidate_unavailable")

    def test_goal_target_supports_a_raw_pose_and_a_mapping(self):
        from types import SimpleNamespace
        pose = SimpleNamespace(position=np.array([[1.0, 2.0, 3.0]]),
                               quaternion=np.array([[1.0, 0.0, 0.0, 0.0]]))
        start, quaternion = hooks.goal_tool_target(pose, self.tool)
        np.testing.assert_allclose(start, [[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(quaternion, [[1.0, 0.0, 0.0, 0.0]])
        mapping = SimpleNamespace(tool_poses={self.tool: pose})
        start, quaternion = hooks.goal_tool_target(mapping, self.tool)
        np.testing.assert_allclose(start, [[1.0, 2.0, 3.0]])
        missing = SimpleNamespace(tool_poses={"gripper_r_other_link": pose})
        start, quaternion = hooks.goal_tool_target(missing, self.tool)
        np.testing.assert_allclose(start, [[1.0, 2.0, 3.0]])


if __name__ == "__main__":
    unittest.main()

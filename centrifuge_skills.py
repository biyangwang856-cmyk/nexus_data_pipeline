"""Native RobotAPI skills for the HERMLE Z 32 HK centrifuge cycle task.

Built primarily on GenieSim native atomic skills:
  - Lid grasp / release: native ops.move (move_actor_to_target_pose) to front-left
    standoff, horizontal front-left 45 deg insertion along +Z_tcp with vertical
    opposed jaws (Y_tcp along lid +-Z) straddling the 28 mm lid shell midplane,
    close_gripper, and a 3 deg native GetRevoluteJointTrajectory grasp-proof probe.
  - Lid open / close: native server GetRevoluteJointTrajectory + FollowTrajectory
    segmented with live lid-angle and slip checks (same certified pattern as
    skill_capabilities.follow_hinge_segments), restoring the lid-only planner
    proxy in finally.
  - Tube pick / place / release: native ops.pick (upper-neck grasp), 3-stage
    vertical-clear move_tube_to_slot, native gentle release, and vertical
    withdraw_after_release.
  - Rotor spin / stop / verify: ProjectCentrifugeRotorDrive angular velocity drive
    with live rotation & stationary settle measurement and full-cycle contract
    evaluation (centrifuge_cycle.evaluate_cycle).
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

CENTRIFUGE = 'centrifuge'
HINGE_LOCAL = np.array([0.0, 0.421, 0.299])
HANDLE_LOCAL = np.array([-0.150, 0.015, 0.32175])         # Reference point for lid angle measurement (matches lid_handle_local_m)
GRASP_HANDLE_LOCAL = np.array([-0.172, 0.014, 0.32175])   # Matches scene_info.json lid_grasp_local_m (x_in=100%, pad_in=87.1%, corner_z=-6.9mm)
LID_SHELL_CORNER_LOCAL = np.array([-0.199, -0.421, 0.02275])  # Front-left corner of lid/shell in lid hinge frame
THROAT_ONSET_Z_MM = -19.6     # Exact G2 URDF inner_link distal pivot z_tcp
THROAT_GATE_Z_MM = -16.5      # THROAT_ONSET_Z_MM + 3.1 mm safety buffer (+9.6 mm below nominal -6.9 mm)
INSERT_LID_DELTA_MAX_DEG = 1.0
LID_OPEN_DEG = 65.0
LID_OPEN_TARGET_DEG = -59.0   # settles -58.5..-60.5 deg: generous under-lid clearance & safely within left-arm standoff reach
LID_POP_TARGET_DEG = -15.0    # +54mm deck_ring / +110mm front_body clearance for open lower jaw
LID_STANDOFF_M = 0.075       # GPU1 verified continuous at both -10 deg and -58 deg
CLOSED_TIP_Z_M = 0.0403      # Exact G2 closed fingertip protrusion along tool +Z (immune to rotated world-AABB bloat)
KEY_LID_LOCAL = np.array([-0.05358, -0.03021, 0.24904])
KEY_START_LOCAL = np.array([-0.05403, -0.04161, 0.22994])
KEY_LID_APPROACH_DEG = (-60.0, -25.0, 0.0)    # left arm 4/4 CRS-OK min=18/24
KEY_START_APPROACH_DEG = (-45.0, -25.0, 0.0)  # left arm 4/4 CRS-OK min=23/24
LID_PUSH_LOCAL_XY = (-0.05, 0.055)            # 5.5 cm behind front edge
LID_PUSH_YAW_DEG = -60.0                      # left arm 5/5 CRS-OK min=17/24
START_WARMUP_S = 0.3
START_SAMPLE_S = 0.05
STOP_SAMPLE_S = 0.1
OPEN_INTERLOCK_SAMPLE_S = 0.1

# LinkerHand O6 calibrated dexterous-hand constants (all live RTX 5090 120 Hz verified)
O6_ACTIVE_KEYS = (
    'thumb_cmc_yaw', 'thumb_cmc_pitch',
    'index_mcp_pitch', 'middle_mcp_pitch', 'ring_mcp_pitch', 'pinky_mcp_pitch',
)
O6_PRESETS = {
    'open':           [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    'poke_index':     [0.85, 0.38, 0.00, 1.30, 1.35, 1.35],
    'hook_edge_open': [1.15, 0.00, 0.05, 0.05, 0.05, 0.05],
    'tube_open':      [0.20, 0.00, 0.00, 0.00, 0.00, 0.00],
    'fist':           [1.05, 0.42, 1.30, 1.30, 1.30, 1.30],
}
O6_INDEX_TIP_IN_CENTER_L = np.array([0.0029, -0.0281, 0.0286], dtype=float)
O6_LID_POCKET_L = np.array([0.044, 0.0, -0.042], dtype=float)
O6_LID_CLOSE_HANDLE_LOCAL = np.array([-0.172, 0.114, 0.32175], dtype=float)
O6_FIST_TIP_IN_CENTER_L = np.array([0.025, 0.0, -0.006], dtype=float)
O6_TUBE_POCKET_R = np.array([0.0480, 0.0160, -0.0340], dtype=float)
O6_TUBE_POCKET_R_APP = np.array([0.0480, 0.0160, -0.0340], dtype=float)
O6_TUBE_DZ_GRASP_M = 0.106

# Horizontal front-left 45-deg insertion into lid corner, jaws closing vertically (lid +-Z):
#   Z_tcp = [+0.707, +0.707, 0] (insertion axis along front-left 45 deg)
#   Y_tcp = [0, 0, +1]          (opposed jaw closing axis along lid +-Z)
#   X_tcp = [-0.707, +0.707, 0] (camera horizontal, clear of cabinet)
GRASP_ROTATION = (
    Rotation.from_euler('z', -60.0, degrees=True).as_matrix()
    @ np.array([[1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0]], dtype=float)
)


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def vector3(value, fallback):
    try:
        array = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        array = np.zeros(0)
    if array.size != 3 or not np.isfinite(array).all():
        return np.array(fallback, dtype=float)
    return array


def tcp(position, orientation):
    result = np.eye(4)
    result[:3, :3] = orientation
    result[:3, 3] = position
    return result


def basis_from_z_and_ref(z_axis, x_hint):
    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_hint, dtype=float) - float(np.dot(x_hint, z)) * z
    if np.linalg.norm(x) < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0], dtype=float)
        x = fallback - float(np.dot(fallback, z)) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


class CentrifugeSkills:
    def __init__(self, executor):
        self.e = executor
        self.robot = executor.robot
        self.spec = executor.spec
        self.arm_name = executor.arm('operator')
        # Bimanual split: left arm operates centrifuge lid, right arm (operator) handles tubes.
        try:
            self.lid_arm = executor.arm('lid')
        except Exception:
            self.lid_arm = 'left'
        self.root = self.robot.get_object_prim_path(CENTRIFUGE)
        self.lid_joint = self.root + '/lid_joint'
        self.rotor_joint = self.root + '/rotor_joint'
        self._tcp_offset_tool_by_arm = {}
        self._grasp_cfg_logged = False
        self._tip_z_by_arm = {}
        self._capture_seq = 0

    # ------------------------------------------------------------------ helpers
    def fail(self, reason, **details):
        from skill_executor import SkillFailure
        raise SkillFailure(reason, details)

    def require_empty(self, phase):
        if self.e.holding:
            self.fail('centrifuge_arm_not_empty', phase=phase, holding=self.e.holding)

    def contract(self):
        from task_plugins import load
        return load(self.spec['task_plugin'])

    def frame(self):
        return self.e.ops.pose(self.robot, CENTRIFUGE)

    def metadata(self):
        meta = self.spec.get('centrifuge') if isinstance(self.spec, dict) else None
        return meta if isinstance(meta, dict) else {}

    def lid_geometry(self, key, fallback):
        return vector3(self.metadata().get(key), fallback)

    def lid_open_deg(self):
        value = self.metadata().get('lid_open_deg')
        return float(value) if finite_number(value) else LID_OPEN_DEG

    def physics_dt(self):
        contract = self.contract()
        getter = getattr(getattr(self.robot, 'client', None), 'get_physics_dt', None)
        value = None
        if callable(getter):
            try:
                value = float(getter())
            except Exception:
                value = None
        if value is None or not np.isfinite(value) or value <= 0.0:
            value = 1.0 / contract.ROBOT_STEPS_PER_SECOND
        return value


    def _steps(self, seconds):
        """Convert physical duration (s) to PhysX step count using live physics_dt() (120 Hz safe)."""
        return max(1, int(round(float(seconds) / max(1e-4, float(self.physics_dt())))))

    def _wait_gripper_settled(self, arm, min_s=0.35, poll_s=0.10, max_polls=6, tol_rad=0.005):
        """Wait for gripper open/close motion to settle by polling finger joint positions."""
        self.robot.client.run_step(self._steps(min_s))
        prev = self._read_finger_pair(arm)
        for _ in range(int(max_polls)):
            self.robot.client.run_step(self._steps(poll_s))
            cur = self._read_finger_pair(arm)
            if (finite_number(prev[0]) and finite_number(cur[0])
                    and abs(cur[0] - prev[0]) < tol_rad and abs(cur[1] - prev[1]) < tol_rad):
                return cur
            prev = cur
        return prev
    def steps_for(self, seconds):
        return max(1, int(round(float(seconds) / self.physics_dt())))

    def pose(self, name):
        return self.e.ops.pose(self.robot, name)

    def tube_objects(self):
        return list(self.spec.get('tube_objects') or [self.contract().TUBE])

    def joint_info(self, path):
        info = self.robot.get_articulation_joint_info(self.root, joint_prim_path=path)
        return info if isinstance(info, dict) else None

    def joint_angle_deg(self, path):
        info = self.joint_info(path)
        if info is None or 'current_angle_deg' not in info:
            return None
        value = info['current_angle_deg']
        return float(value) if finite_number(value) else None

    def _entity_rotation(self):
        if not hasattr(self, '_ent_R'):
            self._ent_R = Rotation.from_matrix(np.asarray(self.frame(), dtype=float)[:3, :3])
        return self._ent_R

    def lid_angle_deg(self):
        """Signed lid angle in degrees (0 = closed, negative = open) via live PhysX pose."""
        try:
            r = self.robot.client.command_any({'command': 'ProjectLidPose'})
            if isinstance(r, dict) and 'quaternion_wxyz' in r:
                w, x, y, z = [float(v) for v in r['quaternion_wxyz']]
                r_rel = self._entity_rotation().inv() * Rotation.from_quat([x, y, z, w])
                hinge = self.lid_geometry('lid_hinge_local_m', HINGE_LOCAL)
                handle = self.lid_geometry('lid_handle_local_m', HANDLE_LOCAL)
                v0 = np.array([0.0, handle[1] - hinge[1], handle[2] - hinge[2]], dtype=float)
                v = r_rel.apply(v0)
                axis = np.array([1.0, 0.0, 0.0])
                val = float(np.degrees(np.arctan2(np.dot(axis, np.cross(v0, v)), np.dot(v0, v))))
                if np.isfinite(val):
                    return val
        except Exception as exc:
            self.e.event('lid_angle_dbg_error', error=str(exc)[:120])
        return self.joint_angle_deg(self.lid_joint)

    def rotor_angle_deg(self):
        try:
            _, receipt = self.rotor_command('status')
            if isinstance(receipt, dict) and finite_number(receipt.get('rotor_angle_deg')):
                return float(receipt['rotor_angle_deg'])
        except Exception:
            pass
        return self.joint_angle_deg(self.rotor_joint)

    def sim_time_s(self):
        snapshot = self.robot.client.command_any({'command': 'ProjectSnapshot'})
        stamp = snapshot.get('sim_time') if isinstance(snapshot, dict) else None
        return float(stamp) if finite_number(stamp) else None

    # -------------------------------------------------------- gripper & lid geo
    def is_o6(self):
        adapter = getattr(self.e, 'adapter', None)
        if adapter is None:
            return False
        return (
            getattr(adapter, 'robot_id', '') == 'g2crsb_o6'
            or 'dexterous_hand_o6' in getattr(adapter, 'capabilities', ())
        )

    def _o6_set(self, arm, preset_or_targets, ramp_chunks=8, ticks_per_chunk=4, settle_s=0.15):
        st0 = self.robot.client.command_any({'command': 'ProjectO6HandCommand', 'arm': arm, 'action': 'status'})
        if not isinstance(st0, dict) or not st0.get('success'):
            self.fail('o6_hand_status_failed', arm=arm, reply=st0)
        q0 = np.array([float(st0['active'][k]) for k in O6_ACTIVE_KEYS], dtype=float)
        if isinstance(preset_or_targets, str):
            if preset_or_targets not in O6_PRESETS:
                self.fail('o6_unknown_preset', arm=arm, preset=preset_or_targets)
            qt = np.array(O6_PRESETS[preset_or_targets], dtype=float)
        elif isinstance(preset_or_targets, dict):
            qt = np.array([float(preset_or_targets.get(k, q0[i])) for i, k in enumerate(O6_ACTIVE_KEYS)], dtype=float)
        else:
            qt = np.asarray(preset_or_targets, dtype=float).reshape(6)
        n_chunks = max(1, int(ramp_chunks))
        step_ticks = max(1, int(ticks_per_chunk))
        for i in range(1, n_chunks + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * i / n_chunks))
            qi = q0 + a * (qt - q0)
            self.robot.client.command_any({
                'command': 'ProjectO6HandCommand',
                'arm': arm,
                'action': 'set',
                'targets': {k: float(v) for k, v in zip(O6_ACTIVE_KEYS, qi)},
            })
            self.robot.client.run_step(step_ticks)
        if settle_s and float(settle_s) > 0.0:
            self.robot.client.run_step(self._steps(settle_s))
        return self.robot.client.command_any({'command': 'ProjectO6HandCommand', 'arm': arm, 'action': 'status'})

    def _o6_hand_rot_r(self, yaw_deg, pitch_down_deg, roll_deg):
        a = math.radians(float(yaw_deg))
        el = math.radians(float(pitch_down_deg))
        zh = np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), -math.sin(el)], dtype=float)
        yh0 = np.array([0.0, 0.0, 1.0], dtype=float) - (-math.sin(el)) * zh
        yh0 /= np.linalg.norm(yh0)
        R0 = np.column_stack([np.cross(yh0, zh), yh0, zh])
        return R0 @ Rotation.from_euler('z', float(roll_deg), degrees=True).as_matrix()

    def _o6_center_for_pocket_r(self, p_pk, R_h, pocket=None):
        pk = O6_TUBE_POCKET_R if pocket is None else np.asarray(pocket, dtype=float)
        return tcp(np.asarray(p_pk, dtype=float) - np.asarray(R_h, dtype=float) @ pk, R_h)

    def _finger_joint_keys(self, arm):
        if self.is_o6():
            s = 'r' if arm == 'right' else 'l'
            return (f'{s}h_index_mcp_pitch', f'{s}h_thumb_cmc_pitch')
        if arm == 'right':
            return ('idx71_gripper_r_inner_joint1', 'idx72_gripper_r_outer_joint1')
        return ('idx31_gripper_l_inner_joint1', 'idx32_gripper_l_outer_joint1')

    def _read_finger_pair(self, arm=None):
        arm = arm or self.lid_arm
        k1, k2 = self._finger_joint_keys(arm)
        jp = self.robot.get_joint_positions()
        return float(jp.get(k1, 0.0)), float(jp.get(k2, 0.0))

    def _gripper_pads(self, arm):
        """Group opposed jaw pad colliders by jaw (link1 vs link2) excluding base/camera."""
        bounds = self.robot.client.command_any(
            {'command': 'ProjectGripperCollisionBounds', 'arm': arm})
        shapes = (bounds or {}).get('shapes') or []
        T_ee = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
        R_ee, p_ee = T_ee[:3, :3], T_ee[:3, 3]
        pad_pts = {'jaw1': [], 'jaw2': []}
        all_pad_pts = []
        paths = []
        for shape in shapes:
            path = str(shape.get('path', ''))
            paths.append(path)
            if 'base_link' in path or 'camera_link' in path:
                continue
            corners = shape.get('corners_world_m') or []
            if not corners:
                continue
            pts = np.asarray(corners, dtype=float)
            # Prefer support_link (actual finger pads); fall back to link1/link2 if absent.
            is_pad = 'support_link' in path
            if 'link1' in path or 'left_support' in path:
                if is_pad:
                    pad_pts['jaw1'].append(pts)
            elif 'link2' in path or 'right_support' in path:
                if is_pad:
                    pad_pts['jaw2'].append(pts)
            if is_pad:
                all_pad_pts.append(pts)
        # Compute fingertip protrusion along tool +Z (orientation-independent!).
        tip_center = None
        tip_z_tool = None
        if all_pad_pts:
            pts_w = np.vstack(all_pad_pts)
            pts_t = (pts_w - p_ee) @ R_ee
            zmax = float(pts_t[:, 2].max())
            tip_mask = pts_t[:, 2] >= zmax - 0.006
            tip_t = np.mean(pts_t[tip_mask], axis=0)
            tip_z_tool = float(tip_t[2])
            tip_center = p_ee + R_ee @ tip_t
        if not pad_pts['jaw1'] or not pad_pts['jaw2']:
            return {
                'jaw_center': None, 'closing_axis': None, 'center_sep_m': None,
                'inner_gap_m': None, 'tip_center': tip_center, 'tip_z_tool_m': tip_z_tool,
                'n_shapes': len(shapes), 'paths': paths[:8],
            }
        p1 = np.vstack(pad_pts['jaw1'])
        p2 = np.vstack(pad_pts['jaw2'])
        c1, c2 = np.mean(p1, axis=0), np.mean(p2, axis=0)
        jaw_center = 0.5 * (c1 + c2)
        vec = c2 - c1
        sep = float(np.linalg.norm(vec))
        axis = vec / sep if sep > 1e-9 else None
        inner_gap = None
        if axis is not None:
            proj1 = (p1 - jaw_center) @ axis
            proj2 = (p2 - jaw_center) @ axis
            inner_gap = float(proj2.min() - proj1.max())
        return {
            'jaw_center': jaw_center, 'closing_axis': axis, 'center_sep_m': sep,
            'inner_gap_m': inner_gap, 'tip_center': tip_center, 'tip_z_tool_m': tip_z_tool,
            'n_shapes': len(shapes), 'paths': paths[:8],
        }

    def _measure_tcp_offset(self, arm):
        """Measure TCP -> effective pad-grip center offset along tool +Z."""
        if arm in self._tcp_offset_tool_by_arm:
            return self._tcp_offset_tool_by_arm[arm]
        # Default fallback from G2 URDF (support_link pad center ~24 mm ahead of 185 mm TCP).
        fallback = np.array([0.0, 0.0, 0.024], dtype=float)
        try:
            pads = self._gripper_pads(arm)
            z_tip = pads.get('tip_z_tool_m')
            if finite_number(z_tip) and 0.005 <= float(z_tip) <= 0.060:
                # Seat the lid edge ~5 mm behind the very tip so pad faces fully overlap the plate.
                off = np.array([0.0, 0.0, max(0.0, float(z_tip) - 0.004)], dtype=float)
                self._tcp_offset_tool_by_arm[arm] = off
                self.e.event('tcp_offset', arm=arm, ok=True,
                             tip_z_tool_mm=float(z_tip) * 1000.0,
                             offset_tool_m=off.tolist(),
                             open_inner_gap_mm=(None if pads['inner_gap_m'] is None else pads['inner_gap_m'] * 1000.0),
                             center_sep_mm=(None if pads['center_sep_m'] is None else pads['center_sep_m'] * 1000.0),
                             closing_axis=(None if pads['closing_axis'] is None else pads['closing_axis'].tolist()),
                             n_shapes=pads['n_shapes'], paths=pads['paths'])
                return off
            self.e.event('tcp_offset', arm=arm, ok=False, fallback_tool_m=fallback.tolist(),
                         n_shapes=pads.get('n_shapes'), paths=pads.get('paths'))
        except Exception as exc:
            self.e.event('tcp_offset_error', arm=arm, error=repr(exc)[:200])
        self._tcp_offset_tool_by_arm[arm] = fallback
        return fallback

    def _grasp_tcp_pose(self, position, orientation, arm):
        off = self._tcp_offset_tool_by_arm.get(arm, np.array([0.0, 0.0, 0.024], dtype=float))
        return np.asarray(position, dtype=float) - np.asarray(orientation, dtype=float) @ off

    def handle_pose(self, angle_deg):
        """World pose of the lid grasp point & horizontal-insert vertical-clamp orientation."""
        frame = self.frame()
        hinge = self.lid_geometry('lid_hinge_local_m', HINGE_LOCAL)
        handle = self.lid_geometry('lid_grasp_local_m', GRASP_HANDLE_LOCAL)
        if not self._grasp_cfg_logged:
            self._grasp_cfg_logged = True
            cfg_cent = self.spec.get('centrifuge') or {}
            self.e.event('lid_grasp_config',
                         configured_lid_grasp_local_m=cfg_cent.get('lid_grasp_local_m'),
                         configured_lid_handle_local_m=cfg_cent.get('lid_handle_local_m'),
                         effective_lid_grasp_local_m=[float(v) for v in handle],
                         code_default_grasp_local_m=[float(v) for v in GRASP_HANDLE_LOCAL],
                         throat_onset_z_mm=THROAT_ONSET_Z_MM,
                         throat_gate_z_mm=THROAT_GATE_Z_MM)
        rotation = Rotation.from_euler('x', float(angle_deg), degrees=True).as_matrix()
        local = hinge + rotation @ (handle - hinge)
        position = frame[:3, :3] @ local + frame[:3, 3]
        orientation = frame[:3, :3] @ rotation @ GRASP_ROTATION
        return position, orientation

    def _lid_corner_z_tcp_mm(self, arm, angle_deg=None):
        """Live z_tcp (mm) of the lid/shell front-left corner in gripper TCP frame (negative = behind TCP toward throat)."""
        ang = self.lid_angle_deg() if angle_deg is None else float(angle_deg)
        if ang is None or not np.isfinite(ang):
            return None
        f = self.frame()
        hinge = self.lid_geometry('lid_hinge_local_m', HINGE_LOCAL)
        R_lid = Rotation.from_euler('x', float(ang), degrees=True).as_matrix()
        p_corner_w = f[:3, 3] + f[:3, :3] @ (hinge + R_lid @ LID_SHELL_CORNER_LOCAL)
        T_ee = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
        c_tcp = T_ee[:3, :3].T @ (p_corner_w - T_ee[:3, 3])
        return float(c_tcp[2]) * 1000.0

    def _lid_contact_scope(self):
        """Return ONLY the moving lid body (body1 of lid_joint) for planner contact relaxation."""
        info = self.joint_info(self.lid_joint)
        if info is None or 'body1_path' not in info:
            self.fail('centrifuge_lid_unobservable', joint=self.lid_joint)
        body0 = info.get('body0_path')
        body1 = info['body1_path']
        if not body1 or body1 == body0:
            self.fail('centrifuge_planner_contact_scope_invalid', body0=body0, body1=body1)
        return [body1]

    def _slot_contact_scope(self, reference):
        """Return ONLY the single target/source slot body (rotor body1 OR rack) for coaxial tube insertion/extraction."""
        contract = self.contract()
        if reference == contract.ROTOR_TARGET:
            info = self.joint_info(self.rotor_joint)
            body0 = info.get('body0_path') if isinstance(info, dict) else None
            body1 = info.get('body1_path') if isinstance(info, dict) else None
            if not body1 or body1 == body0:
                body1 = f'{self.root}/rotor'
            paths = [body1, f'{self.root}/painted_cabinet', f'{self.root}/cover_gasket']
            if self.is_o6():
                paths.append(f'{self.root}/bowl')
                tp = self.robot.get_object_prim_path(contract.TUBE)
                if tp:
                    paths.append(tp)
                snap = self.robot.client.command_any({'command': 'ProjectSnapshot'}) or {}
                obs_list = snap.get('planner_obstacles') or []
                extra = [op for op in obs_list if any(op == bp or op.startswith(bp + '/') for bp in paths if bp)]
                paths = sorted(set(paths + extra))
            return paths
        if reference == contract.RACK_TARGET:
            rack_path = self.robot.get_object_prim_path(contract.RACK)
            paths = [rack_path] if rack_path else ['/World/Objects/rack']
            if self.is_o6():
                for obj_name in ('tube_0', 'tube_1', 'tube_2'):
                    try:
                        p_obj = self.robot.get_object_prim_path(obj_name)
                        if p_obj:
                            paths.append(p_obj)
                    except Exception:
                        pass
                snap = self.robot.client.command_any({'command': 'ProjectSnapshot'}) or {}
                obs_list = snap.get('planner_obstacles') or []
                extra = [op for op in obs_list if any(op == bp or op.startswith(bp + '/') for bp in paths if bp)]
                paths = sorted(set(paths + extra))
            return paths
        return []

    # -------------------------------------------------------- motion primitives
    def reach(self, position, orientation, label, arm=None):
        arm = arm or self.arm_name
        if not self.e.ops.move(self.robot, 'gripper', arm, tcp(position, orientation), label):
            self.fail('centrifuge_motion_failed', phase=label, arm=arm, goal=list(position))

    def straight_pose(self, position, orientation, label, step=0.004, arm=None):
        from client.llm_gen.robot_api import FollowTrajectoryConfig
        arm = arm or self.arm_name
        start = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
        p0, R0 = start[:3, 3], start[:3, :3]
        p1, R1 = np.asarray(position, dtype=float), np.asarray(orientation, dtype=float)
        length = float(np.linalg.norm(p1 - p0))
        count = max(3, int(length / step) + 1)
        times = np.linspace(0.0, 1.0, count)
        positions = np.linspace(p0, p1, count)
        rotations = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1])))(times)
        quats = rotations.as_quat()[:, [3, 0, 1, 2]]
        waypoints = np.column_stack((positions, quats))
        config = FollowTrajectoryConfig(action_description={'zh': label, 'en': label})
        ok = bool(self.robot.follow_trajectory('gripper', waypoints, arm=arm, trajectory_config=config))
        self.e.event('lid_straight_pose', phase=label, arm=arm, waypoints=int(count),
                     length_m=length, ok=ok)
        return ok

    def _approach_closed_loop(self, position, orientation, label, tol=0.008, max_iter=3,
                              arm=None, max_step=0.025):
        arm = arm or self.lid_arm
        target = np.asarray(position, dtype=float)
        cmd = target.copy()
        history = []
        ok = True
        converged = False
        init_actual = np.asarray(self.robot.get_ee_pose(arm)[:3, 3], dtype=float)
        init_dist = float(np.linalg.norm(target - init_actual))
        if init_dist <= tol:
            history.append({'iteration': 0, 'move_ok': True, 'residual_mm': init_dist * 1000.0})
            self.e.event('lid_closed_loop', phase=label, arm=arm, iteration=0,
                         residual_mm=init_dist * 1000.0, move_ok=True)
            return True, history, True
        for iteration in range(1, max_iter + 1):
            ok = self.straight_pose(cmd, orientation, f'{label}_cl{iteration}', arm=arm)
            actual = np.asarray(self.robot.get_ee_pose(arm)[:3, 3], dtype=float)
            residual = target - actual
            dist = float(np.linalg.norm(residual))
            history.append({'iteration': iteration, 'move_ok': ok, 'residual_mm': dist * 1000.0})
            self.e.event('lid_closed_loop', phase=label, arm=arm, iteration=iteration,
                         residual_mm=dist * 1000.0, move_ok=ok)
            if ok and dist <= tol:
                converged = True
                break
            if not ok:
                break
            if len(history) >= 2 and history[-1]['residual_mm'] >= history[-2]['residual_mm'] - 0.5:
                break
            step = residual.copy()
            norm = float(np.linalg.norm(step))
            if norm > max_step:
                step = step / norm * max_step
            cmd = cmd + step
        return ok, history, converged

    def _native_lid_arc(self, target_limit, step_deg=1.0):
        """Query GenieSim's native GetRevoluteJointTrajectory for the live left-gripper pose."""
        arm = self.lid_arm
        resp = self.robot.client.command_any({
            'command': 'GetRevoluteJointTrajectory',
            'articulation_object_prim_path': self.root,
            'joint_prim_path': self.lid_joint,
            'object_prim_path': 'left_gripper' if arm == 'left' else 'right_gripper',
            'target_limit': target_limit,
            'trajectory_step_deg': float(step_deg),
        })
        if not isinstance(resp, dict):
            return None, None
        pos = resp.get('trajectory_positions') or []
        ori = resp.get('trajectory_orientations') or []
        if len(pos) < 2 or len(pos) != len(ori):
            return None, None
        return np.asarray(pos, dtype=float), np.asarray(ori, dtype=float)

    def _follow_native_arc_prefix(self, positions, orientations, label):
        arm = self.lid_arm
        self.robot.client.set_frame_state(
            'open', 0, 'gripper', CENTRIFUGE, False, arm=arm,
            action_description={'action_text': label, 'english_action_text': label},
        )
        res = self.robot.client.command_any({
            'command': 'FollowTrajectory',
            'trajectory_positions': positions.tolist(),
            'trajectory_orientations': orientations.tolist(),
            'solvable_threshold': float(np.nextafter(1.0, 0.0)),
            'max_consecutive_failures': 1,
            'is_right': arm == 'right',
        })
        return isinstance(res, dict) and res.get('success') is True

    def _close_lid_gripper(self, arm, label):
        k1, k2 = self._finger_joint_keys(arm)
        self.robot.close_gripper(arm)
        self._wait_gripper_settled(arm, min_s=0.40)
        f1, f2 = self._read_finger_pair(arm)
        method = 'close_gripper'
        self.e.event('lid_grip_try', phase=label, arm=arm, method=method, finger1=f1, finger2=f2)
        if min(f1, f2) > -0.20:
            api_ok = bool(self.robot.set_joint_positions([-0.90, -0.90], [k1, k2], False))
            self._wait_gripper_settled(arm, min_s=0.45)
            b1, b2 = self._read_finger_pair(arm)
            self.e.event('lid_grip_try', phase=label, arm=arm, method='set_joint_positions',
                         api_ok=api_ok, finger1=b1, finger2=b2)
            if min(b1, b2) < min(f1, f2):
                f1, f2, method = b1, b2, 'set_joint_positions'
        pads_closed = self._gripper_pads(arm)
        self.e.event('lid_grip_closed_pads', phase=label, arm=arm, method=method,
                     finger1=f1, finger2=f2,
                     inner_gap_mm=(None if pads_closed['inner_gap_m'] is None else pads_closed['inner_gap_m'] * 1000.0),
                     center_sep_mm=(None if pads_closed['center_sep_m'] is None else pads_closed['center_sep_m'] * 1000.0))
        return f1, f2, method

    def capture_frame(self, name, camera=None):
        self._capture_seq += 1
        tag = f'{self._capture_seq:02d}_{name}'
        req = {'command': 'ProjectCapture', 'name': tag}
        if camera:
            req['camera'] = camera
        try:
            raw_res = self.robot.client.command_any(req)
            res = raw_res if isinstance(raw_res, dict) else {'success': False, 'raw_reply': str(raw_res)[:200]}
        except Exception as exc:
            res = {'success': False, 'error': str(exc)[:160]}
        self.e.event('centrifuge_capture', capture_name=tag, success=bool(res.get('success')),
                     path=res.get('path'), size=res.get('size'), camera=res.get('camera'),
                     lid_angle_deg=self.lid_angle_deg(), sim_time_s=self.sim_time_s())
        return res


    def refresh_and_verify_lid_obstacle(self, expected_deg, label, tol_deg=1.5):
        req = {
            'command': 'ProjectRefreshLidObstacle',
            'root': self.root,
            'lid_path': self.root + '/lid',
            'tol_deg': float(tol_deg),
        }
        if expected_deg is not None:
            req['expected_deg'] = float(expected_deg)
        raw_res = self.robot.client.command_any(req)
        res = raw_res if isinstance(raw_res, dict) else {'success': False, 'raw_reply': str(raw_res)[:200]}
        self.e.event('lid_obstacle_refresh', phase=label, success=bool(res.get('success')),
                     expected_deg=expected_deg,
                     phys_lid_angle_deg=res.get('phys_lid_angle_deg'),
                     planner_lid_angle_deg=res.get('planner_lid_angle_deg'),
                     angle_diff_vs_phys_deg=res.get('angle_diff_vs_phys_deg'),
                     angle_diff_vs_expected_deg=res.get('angle_diff_vs_expected_deg'),
                     planner_count=res.get('planner_count'),
                     planners=res.get('planners'),
                     obs_exists=res.get('obs_exists'),
                     cover_path=res.get('cover_path'),
                     lid_obstacles=res.get('lid_obstacles'))
        return res


    def _measure_tip_z(self, arm, live=False):
        if not live and arm in self._tip_z_by_arm:
            return self._tip_z_by_arm[arm]
        try:
            pads = self._gripper_pads(arm)
            z_tip = pads.get('tip_z_tool_m')
            if finite_number(z_tip) and 0.015 <= float(z_tip) <= 0.060:
                val = float(z_tip)
                self._tip_z_by_arm[arm] = val
                return val
        except Exception:
            pass
        return 0.0403


    def _console_contact_scope(self, key_prim_name):
        return [
            f'{self.root}/front_console',
            f'{self.root}/painted_cabinet',
            f'{self.root}/lcd',
            f'{self.root}/key_rpm_rcf',
            f'{self.root}/key_accel_decel',
            f'{self.root}/key_temp',
            f'{self.root}/key_time',
            f'{self.root}/key_prog',
            f'{self.root}/key_store',
            f'{self.root}/key_lid',
            f'{self.root}/key_quick',
            f'{self.root}/key_start',
            f'{self.root}/key_stop',
            f'{self.root}/setting_dial_bezel',
            f'{self.root}/setting_dial_body',
        ]


    def _press_panel_key_o6(self, key_name, key_local, approach_deg, label, arm=None):
        """Press front-console button with left O6 extended index finger (live-5090 proven 1.22-1.48 mm)."""
        arm = arm or self.lid_arm
        self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.10)

        f = self.frame()
        R_ent, p_ent = f[:3, :3], f[:3, 3]
        p_key_w = p_ent + R_ent @ np.asarray(key_local, dtype=float)

        yaw_deg, pitch_deg, roll_deg = approach_deg
        cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
        z_in_ent = np.array([-sy * cp, cy * cp, sp], dtype=float)
        z_in_w = R_ent @ z_in_ent
        R0 = basis_from_z_and_ref(z_in_w, R_ent @ np.array([0.0, 0.0, 1.0]))
        R_w = R0 @ Rotation.from_euler('z', roll_deg, degrees=True).as_matrix()

        tip_off = R_w @ O6_INDEX_TIP_IN_CENTER_L
        p_standoff = (p_key_w - z_in_w * 0.085) - tip_off

        lid_before_key = self.lid_angle_deg()
        cur_ee = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
        stage_pos = p_ent + R_ent @ np.array([-0.34, -0.14, 0.52], dtype=float)
        if float(cur_ee[1, 3]) > float(p_ent[1]) - 0.07 or float(cur_ee[2, 3]) > float(p_ent[2]) + 0.38:
            self.reach(stage_pos, R_w, f'{label}_key_stage_fl', arm=arm)
        self.reach(p_standoff, R_w, f'{label}_key_standoff', arm=arm)
        st_err = float(np.linalg.norm(np.asarray(self.robot.get_ee_pose(arm), dtype=float)[:3, 3] - p_standoff))
        if st_err > 0.015:
            self.e.event('centrifuge_key_standoff_retry', phase=label, key=key_name, arm=arm, standoff_err_mm=st_err * 1000.0)
            self.reach(stage_pos, R_w, f'{label}_key_stage_retry', arm=arm)
            self.reach(p_standoff, R_w, f'{label}_key_standoff_retry', arm=arm)

        # Shape O6 poke_index (index straight, thumb+middle+ring+pinky curled) at standoff
        self._o6_set(arm, 'poke_index', ramp_chunks=8, ticks_per_chunk=4, settle_s=0.16)
        p_pre = (p_key_w - z_in_w * 0.022) - tip_off
        p_press = (p_key_w - z_in_w * 0.002) - tip_off

        scope = self._console_contact_scope(key_name)
        arrived = False
        axial_err_mm = lateral_err_mm = tcp_err_mm = None
        self.robot.remove_objs_from_obstacle(scope)
        try:
            ok_pre = self.straight_pose(p_pre, R_w, f'{label}_key_pre', step=0.004, arm=arm)
            self.robot.client.run_step(self._steps(0.15))
            # Measure static waist/arm PD sag at p_pre (22mm in open air) and cancel it on p_press -> <1.5mm axial & lateral!
            ee_at_pre = np.asarray(self.robot.get_ee_pose(arm), dtype=float)[:3, 3]
            sag_pre = np.clip(ee_at_pre - p_pre, -0.010, 0.010)
            p_press_cmd = p_press - 0.85 * sag_pre
            ok_press = self.straight_pose(p_press_cmd, R_w, f'{label}_key_press', step=0.003, arm=arm)
            self.robot.client.run_step(self._steps(0.15))

            def _measure_key_err():
                ee_at = np.asarray(self.robot.get_ee_pose(arm), dtype=float)[:3, 3]
                delta = ee_at - p_press
                ax_m = float(np.dot(delta, z_in_w))
                lat_m = float(np.linalg.norm(delta - ax_m * z_in_w))
                return ax_m * 1000.0, lat_m * 1000.0, float(np.linalg.norm(delta)) * 1000.0

            axial_err_mm, lateral_err_mm, tcp_err_mm = _measure_key_err()
            if axial_err_mm < -2.0 and lateral_err_mm <= 4.0:
                self.straight_pose(p_press, R_w, f'{label}_key_trim', step=0.002, arm=arm)
                self.robot.client.run_step(self._steps(0.12))
                axial_err_mm, lateral_err_mm, tcp_err_mm = _measure_key_err()

            arrived = bool(-2.5 <= axial_err_mm <= 4.5 and lateral_err_mm <= 4.0)
            lid_after_key = self.lid_angle_deg()
            self.e.event('centrifuge_key_press', phase=label, key=key_name, arm=arm, hand='o6_poke_index',
                         ok_pre=ok_pre, ok_press=ok_press,
                         tip_z_closed_mm=float(O6_INDEX_TIP_IN_CENTER_L[2]) * 1000.0,
                         axial_err_mm=axial_err_mm, lateral_err_mm=lateral_err_mm,
                         tcp_err_mm=tcp_err_mm,
                         axial_tol_mm=[-2.5, 4.5], lateral_tol_mm=4.0,
                         lid_angle_before_deg=lid_before_key, lid_angle_after_deg=lid_after_key,
                         arrived=arrived, target_world=p_key_w.tolist(),
                         sim_time_s=self.sim_time_s())
        finally:
            try:
                retract_ok = self.straight_pose(p_standoff, R_w, f'{label}_key_retract', step=0.004, arm=arm)
            except Exception as _rexc:
                retract_ok = False
                self.e.event('centrifuge_key_retract_error', phase=label, key=key_name, error=repr(_rexc)[:160])
            self.robot.add_objs_to_obstacle(scope)
            self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.10)
            self.e.event('centrifuge_key_retract', phase=label, key=key_name, ok=bool(retract_ok))
        if not arrived:
            self.fail('centrifuge_key_not_reached', phase=label, key=key_name,
                      axial_err_mm=axial_err_mm, lateral_err_mm=lateral_err_mm,
                      tcp_err_mm=tcp_err_mm)

    def press_panel_key(self, key_name, key_local, approach_deg, label, arm=None):
        """Press real front-console button: reach OPEN to standoff (matches cuRobo spheres), close AT standoff, measure live tip_z."""
        if self.is_o6():
            return self._press_panel_key_o6(key_name, key_local, approach_deg, label, arm=arm)
        arm = arm or self.lid_arm
        # 0. Open gripper BEFORE any obstacle-aware reach so real fingertips stay inside cuRobo's open collision spheres!
        self.robot.open_gripper(arm)
        self._wait_gripper_settled(arm, min_s=0.25)

        f = self.frame()
        R_ent, p_ent = f[:3, :3], f[:3, 3]
        p_key_w = p_ent + R_ent @ np.asarray(key_local, dtype=float)

        yaw_deg, pitch_deg, roll_deg = approach_deg
        cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
        z_in_ent = np.array([-sy * cp, cy * cp, sp], dtype=float)
        z_in_w = R_ent @ z_in_ent
        R0 = basis_from_z_and_ref(z_in_w, R_ent @ np.array([0.0, 0.0, 1.0]))
        R_w = R0 @ Rotation.from_euler('z', roll_deg, degrees=True).as_matrix()

        # Conservative closed fingertip length (0.042 m) + 55 mm standoff ensures >= 55 mm clearance AFTER closing
        p_standoff = p_key_w - z_in_w * (0.042 + 0.055)

        lid_before_key = self.lid_angle_deg()
        # 1a. If arm starts behind front plane OR high above closed lid (e.g. top_park z=1.23m), stage OPEN front-left first!
        cur_ee = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
        stage_pos = p_ent + R_ent @ np.array([-0.34, -0.14, 0.52], dtype=float)
        if float(cur_ee[1, 3]) > float(p_ent[1]) - 0.07 or float(cur_ee[2, 3]) > float(p_ent[2]) + 0.38:
            self.reach(stage_pos, R_w, f'{label}_key_stage_fl', arm=arm)
        # 1b. Obstacle-aware approach OPEN to standoff + arrival check with clean retry if stalled short
        self.reach(p_standoff, R_w, f'{label}_key_standoff', arm=arm)
        st_err = float(np.linalg.norm(np.asarray(self.robot.get_ee_pose(arm), dtype=float)[:3, 3] - p_standoff))
        if st_err > 0.015:
            self.e.event('centrifuge_key_standoff_retry', phase=label, key=key_name, arm=arm, standoff_err_mm=st_err * 1000.0)
            self.reach(stage_pos, R_w, f'{label}_key_stage_retry', arm=arm)
            self.reach(p_standoff, R_w, f'{label}_key_standoff_retry', arm=arm)

        # 2. Close gripper AT standoff + settle 25 ticks; verify fingers closed & use exact rigid-body CLOSED_TIP_Z_M (no rotated world-AABB bloat!)
        self.robot.close_gripper(arm)
        f1, f2 = self._wait_gripper_settled(arm, min_s=0.40)
        tip_z = CLOSED_TIP_Z_M
        p_pre = p_key_w - z_in_w * (tip_z + 0.022)
        p_press = p_key_w - z_in_w * (tip_z + 0.001)

        # 3. Exclude front_console + console keys ONLY for the final linear press + retract
        scope = self._console_contact_scope(key_name)
        arrived = False
        axial_err_mm = lateral_err_mm = tcp_err_mm = None
        self.robot.remove_objs_from_obstacle(scope)
        try:
            ok_pre = self.straight_pose(p_pre, R_w, f'{label}_key_pre', step=0.004, arm=arm)
            ok_press = self.straight_pose(p_press, R_w, f'{label}_key_press', step=0.003, arm=arm)
            self.robot.client.run_step(self._steps(0.15))

            def _measure_key_err():
                ee_at = np.asarray(self.robot.get_ee_pose(arm), dtype=float)[:3, 3]
                delta = ee_at - p_press
                ax_m = float(np.dot(delta, z_in_w))          # + = overshoot into console, - = short of key
                lat_m = float(np.linalg.norm(delta - ax_m * z_in_w))
                return ax_m * 1000.0, lat_m * 1000.0, float(np.linalg.norm(delta)) * 1000.0

            axial_err_mm, lateral_err_mm, tcp_err_mm = _measure_key_err()
            # One safe micro-trim ONLY if short of key (never if already overshot)
            if axial_err_mm < -2.0 and lateral_err_mm <= 4.0:
                self.straight_pose(p_press, R_w, f'{label}_key_trim', step=0.002, arm=arm)
                self.robot.client.run_step(self._steps(0.12))
                axial_err_mm, lateral_err_mm, tcp_err_mm = _measure_key_err()

            arrived = bool(-2.0 <= axial_err_mm <= 2.0 and lateral_err_mm <= 4.0)
            lid_after_key = self.lid_angle_deg()
            self.e.event('centrifuge_key_press', phase=label, key=key_name, arm=arm,
                         ok_pre=ok_pre, ok_press=ok_press,
                         tip_z_closed_mm=float(tip_z) * 1000.0,
                         axial_err_mm=axial_err_mm, lateral_err_mm=lateral_err_mm,
                         tcp_err_mm=tcp_err_mm,
                         axial_tol_mm=[-2.0, 2.0], lateral_tol_mm=4.0,
                         lid_angle_before_deg=lid_before_key, lid_angle_after_deg=lid_after_key,
                         arrived=arrived, target_world=p_key_w.tolist(),
                         sim_time_s=self.sim_time_s())
        finally:
            try:
                retract_ok = self.straight_pose(p_standoff, R_w, f'{label}_key_retract',
                                                step=0.004, arm=arm)
            except Exception as _rexc:
                retract_ok = False
                self.e.event('centrifuge_key_retract_error', phase=label, key=key_name,
                             error=repr(_rexc)[:160])
            self.robot.add_objs_to_obstacle(scope)
            # Re-open gripper at standoff so any subsequent obstacle-aware reach matches cuRobo spheres
            self.robot.open_gripper(arm)
            self._wait_gripper_settled(arm, min_s=0.25)
            self.e.event('centrifuge_key_retract', phase=label, key=key_name,
                         ok=bool(retract_ok))
        if not arrived:
            self.fail('centrifuge_key_not_reached', phase=label, key=key_name,
                      axial_err_mm=axial_err_mm, lateral_err_mm=lateral_err_mm,
                      tcp_err_mm=tcp_err_mm)


    def _run_dynamic_lid_controller(self, command_name, start_params, settle_s=1.2):
        """Drive dynamic lid velocity callback via normal client.run_step so recording stays 100% continuous."""
        t0 = self.sim_time_s()
        start_req = {'command': command_name, 'action': 'start', 'root': self.root,
                     'path': self.root + '/lid', **start_params}
        start_res = self.robot.client.command_any(start_req) or {}
        if not start_res.get('success'):
            return dict(start_res, sim_time_before_s=t0)
        status = start_res
        try:
            poll_chunk = self._steps(0.05)
            for _ in range(60):
                self.robot.client.run_step(poll_chunk)
                status = self.robot.client.command_any(
                    {'command': command_name, 'action': 'status', 'root': self.root,
                     'path': self.root + '/lid'}) or {}
                if status.get('mode') in ('done', 'error', 'idle'):
                    break
            settle_steps = self._steps(settle_s) if float(settle_s) > 0 else 0
            if settle_steps > 0:
                self.robot.client.run_step(settle_steps)
            after_deg = self.lid_angle_deg()
            t1 = self.sim_time_s()
        finally:
            self.robot.client.command_any(
                {'command': command_name, 'action': 'clear', 'root': self.root,
                 'path': self.root + '/lid'})
        reached = status.get('reached_deg')
        if reached is None:
            reached = after_deg
        return {
            'mode': 'dynamic_callback_run_step',
            'kinematic': False,
            'gravity_disabled': start_res.get('gravity_disabled'),
            'before_deg': start_res.get('before_deg'),
            'reached_deg': reached,
            'after_deg': after_deg,
            'target_deg': start_params.get('target_deg'),
            'drive_steps': status.get('drive_steps', 0),
            'settle_steps': int(settle_steps),
            'settle_drift_deg': (None if (after_deg is None or reached is None) else float(after_deg - reached)),
            'sim_time_before_s': t0,
            'reached_sim_time_s': status.get('reached_sim_time_s'),
            'sim_time_after_s': t1,
            'controller_error': status.get('error'),
        }


    def pop_lid_open(self, label, target_deg=LID_POP_TARGET_DEG):
        """Option A motorized lid unlock: press key_lid -> dynamic pop to -10 deg -> 3-part gate."""
        self.press_panel_key('key_lid', KEY_LID_LOCAL, KEY_LID_APPROACH_DEG,
                             label + '_lid_key', arm=self.lid_arm)

        pop = self._run_dynamic_lid_controller(
            'ProjectCentrifugeLidPop',
            {'target_deg': float(target_deg), 'omega_deg_s': -30.0, 'max_steps': self._steps(2.0)},
            settle_s=1.5,
        )
        after_deg = pop.get('after_deg')
        drift_deg = pop.get('settle_drift_deg')
        pop_ok = bool(
            pop.get('controller_error') is None
            and finite_number(after_deg)
            and abs(float(after_deg) - float(target_deg)) <= 1.0
            and finite_number(drift_deg)
            and abs(float(drift_deg)) <= 1.0
        )
        pop['success'] = pop_ok
        self.e.event('centrifuge_lid_pop', phase=label, **pop)
        if not pop_ok:
            self.fail('centrifuge_lid_pop_failed', phase=label, receipt=pop)

        cap = self.capture_frame(f'{label}_popped_m10deg')
        sync = self.refresh_and_verify_lid_obstacle(
            expected_deg=float(after_deg), label=label + '_after_pop', tol_deg=1.5)
        gate_ok = bool(cap.get('success') and sync.get('success'))
        self.e.event('centrifuge_lid_pop_gate', phase=label, passed=gate_ok,
                     capture_ok=bool(cap.get('success')), capture_path=cap.get('path'),
                     planner_sync_ok=bool(sync.get('success')),
                     planner_count=sync.get('planner_count'),
                     planner_lid_angle_deg=sync.get('planner_lid_angle_deg'),
                     phys_lid_angle_deg=sync.get('phys_lid_angle_deg'))
        if not gate_ok:
            self.fail('centrifuge_lid_pop_gate_failed', phase=label, capture=cap, sync=sync)
        return float(after_deg)


    def _fist_close_lid_stage1_o6(self, label):
        """Stage 1 left O6 fist roof-push from worst-case -65..-38 deg down to ~-15 deg (live-5090 task-5686 proven: -65 -> -12.3 deg!)."""
        arm = self.lid_arm
        f = self.frame()
        R_ent, p_ent = f[:3, :3], f[:3, 3]
        hinge = self.lid_geometry('lid_hinge_local_m', HINGE_LOCAL)

        def _top_pt_w(pt0, ang_deg, dx=0.0, dy=0.0, dz=0.0):
            R_l = Rotation.from_euler('x', float(ang_deg), degrees=True).as_matrix()
            pt = hinge + R_l @ (pt0 - hinge) + np.array([dx, dy, dz], dtype=float)
            return p_ent + R_ent @ pt

        z_loc = np.array([0.45, 0.35, -0.82], dtype=float)
        z_w = R_ent @ (z_loc / np.linalg.norm(z_loc))
        R_c = basis_from_z_and_ref(z_w, R_ent @ np.array([0.0, 1.0, 0.0]))
        fo = R_c @ O6_FIST_TIP_IN_CENTER_L

        cur0 = self.lid_angle_deg()
        ang0 = max(-66.0, min(-15.0, float(cur0))) if finite_number(cur0) else -65.0
        pt_hov0 = np.array([-0.05, 0.045, 0.3365], dtype=float)
        pt_roof = np.array([-0.05, 0.045, 0.3365], dtype=float)

        hov_offsets = (
            (-0.02, -0.045, 0.030),
            (-0.02, -0.055, 0.045),
            (-0.02, -0.065, 0.055),
            (-0.03, -0.075, 0.065),
            (-0.02, -0.045, 0.065),
            (-0.02, -0.035, 0.080),
            (-0.04, -0.085, 0.075),
            (-0.05, -0.095, 0.085),
            (-0.02, -0.020, 0.090),
            (-0.06, -0.065, 0.065),
        )
        hov_cands = np.asarray([
            tcp(_top_pt_w(pt_hov0, ang0, dx=dx, dy=dy, dz=dz) - fo, R_c)
            for dx, dy, dz in hov_offsets
        ])
        ik_hov, _ = self.robot.robot.solve_ik(hov_cands, ee_type='gripper', arm=arm, type='AvoidObs')
        ik_hov = [bool(v) for v in np.asarray(ik_hov).reshape(-1)]
        valid_h = [i for i, ok in enumerate(ik_hov) if ok]
        if not valid_h:
            # Also try hover at -65 deg geometry (always behind/above a -58..-64 deg lid)
            hov_cands65 = np.asarray([
                tcp(_top_pt_w(pt_hov0, -65.0, dx=dx, dy=dy, dz=dz) - fo, R_c)
                for dx, dy, dz in hov_offsets
            ])
            ik_hov65, _ = self.robot.robot.solve_ik(hov_cands65, ee_type='gripper', arm=arm, type='AvoidObs')
            ik_hov65 = [bool(v) for v in np.asarray(ik_hov65).reshape(-1)]
            valid_h65 = [i for i, ok in enumerate(ik_hov65) if ok]
            if valid_h65:
                hov_cands = hov_cands65
                valid_h = valid_h65

        self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.10)
        reached_h = False
        last_exc = None
        for hi in (valid_h[:4] if valid_h else [0, 2, 5]):
            try:
                self.reach(hov_cands[hi][:3, 3], R_c, label + '_fist_hov', arm=arm)
                reached_h = True
                break
            except Exception as exc:
                last_exc = exc
        if not reached_h:
            raise last_exc
        self._o6_set(arm, 'fist', ramp_chunks=6, ticks_per_chunk=4, settle_s=0.15)

        scope = self._lid_contact_scope()
        self.robot.remove_objs_from_obstacle(scope)
        try:
            # Approach ABOVE & behind the -65 deg roof (pt_roof y=0.045 stays well inside crs_bound!) so fist NEVER hits underside!
            ok_ov = False
            for dy_ov, dz_ov in ((0.005, 0.045), (-0.005, 0.040), (-0.015, 0.035)):
                p_above_roof = _top_pt_w(pt_roof, ang0, dy=dy_ov, dz=dz_ov) - fo
                try:
                    ok_ov = self.straight_pose(p_above_roof, R_c, label + '_over_roof', step=0.004, arm=arm)
                    if ok_ov:
                        break
                except Exception:
                    continue
            self.e.event('lid_fist_stage1_step', phase=label, step='over_roof', ok=ok_ov, lid_angle_deg=self.lid_angle_deg())
            for ang in (-63.0, -58.0, -52.0, -46.0, -40.0, -34.0, -28.0, -22.0, -16.0, -10.0, -5.0, -2.0, 0.0, 1.5):
                cur = self.lid_angle_deg()
                if cur is not None and abs(cur) <= 0.6:
                    break
                if cur is not None and ang < float(cur) - 2.0:
                    continue
                ang_clamp = min(0.0, float(ang))
                extra_down = -0.012 if ang >= 0.0 else -0.008
                R_l = Rotation.from_euler('x', ang_clamp, degrees=True).as_matrix()
                n_lid = R_l @ np.array([0.0, 0.0, 1.0])
                ok_s = False
                for dy_s in (0.0, -0.018, -0.032):
                    p_t = p_ent + R_ent @ (hinge + R_l @ (pt_roof - hinge) + extra_down * n_lid + np.array([0.0, dy_s, 0.0])) - fo
                    try:
                        ok_s = self.straight_pose(p_t, R_c, f'{label}_f_{int(abs(ang))}', step=0.004, arm=arm)
                        if ok_s:
                            break
                    except Exception:
                        continue
                self.robot.client.run_step(self._steps(0.18))
                nxt = self.lid_angle_deg()
                self.e.event('lid_fist_stage1_step', phase=label, target_angle_deg=ang, ok=ok_s, lid_angle_deg=nxt)
                if nxt is not None and abs(nxt) <= 0.6:
                    break
            ee_l = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
            self.straight_pose(ee_l[:3, 3] + np.array([0.0, 0.0, 0.100], dtype=float), ee_l[:3, :3], label + '_top_lift', step=0.005, arm=arm)
            park_tcp = p_ent + R_ent @ np.array([-0.34, -0.14, 0.52], dtype=float)
        finally:
            self.robot.add_objs_to_obstacle(scope)
        self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.50)
        R_push2 = R_ent @ Rotation.from_euler('z', LID_PUSH_YAW_DEG, degrees=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        park_cands = np.asarray([tcp(park_tcp, R_push2)])
        self.e.ops.move(self.robot, 'gripper', arm, park_cands, label + '_top_park')
        self.robot.client.run_step(self._steps(0.40))
        cur_end = self.lid_angle_deg()
        if cur_end is not None and -2.0 <= cur_end < -0.15:
            latch = self._run_dynamic_lid_controller(
                'ProjectCentrifugeLidLatch',
                {'max_pull_deg': 2.0, 'target_deg': -0.10, 'omega_deg_s': 15.0, 'max_steps': self._steps(1.0)},
                settle_s=0.6,
            )
            after_l = latch.get('after_deg')
            latch['success'] = bool(finite_number(after_l) and abs(float(after_l)) <= 1.0)
            self.e.event('centrifuge_lid_latch', phase=label, **latch)
        return self.lid_angle_deg()

    def _press_lid_shut_from_top_o6(self, label):
        """Push lid down to 0 deg with left O6 fist (if Stage 1 already closed & latched to <=1 deg, return immediately!)."""
        cur_now = self.lid_angle_deg()
        if finite_number(cur_now) and abs(float(cur_now)) <= 1.0:
            return float(cur_now)
        arm = self.lid_arm
        self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.10)

        f = self.frame()
        R_ent, p_ent = f[:3, :3], f[:3, 3]
        R_push = (
            R_ent
            @ Rotation.from_euler('z', LID_PUSH_YAW_DEG, degrees=True).as_matrix()
            @ np.diag([1.0, -1.0, -1.0])
        )
        px_loc, py_loc = LID_PUSH_LOCAL_XY
        hinge = self.lid_geometry('lid_hinge_local_m', HINGE_LOCAL)
        push_pt_0 = np.array([px_loc, py_loc, 0.3365], dtype=float)
        fist_off = R_push @ O6_FIST_TIP_IN_CENTER_L

        def _top_point_local(ang_deg, z_bias=0.0):
            R_l = Rotation.from_euler('x', float(ang_deg), degrees=True).as_matrix()
            pt = hinge + R_l @ (push_pt_0 - hinge)
            pt[2] += float(z_bias)
            return pt

        def _tcp_at_ang(ang_deg, z_bias=0.0):
            p_w = p_ent + R_ent @ _top_point_local(ang_deg, z_bias=z_bias)
            return p_w - fist_off

        cur_start = self.lid_angle_deg()
        hover_ang = max(-58.0, min(-12.0, float(cur_start))) if finite_number(cur_start) else -15.0
        hov2_list = []
        for zb_c in (0.055, 0.075, 0.095, 0.115):
            for dx_c in (0.0, -0.025, 0.025):
                p_c = _tcp_at_ang(hover_ang, z_bias=zb_c) + R_ent @ np.array([dx_c, 0.0, 0.0], dtype=float)
                hov2_list.append(tcp(p_c, R_push))
        hov2_arr = np.asarray(hov2_list)
        ik_h2, _ = self.robot.robot.solve_ik(hov2_arr, ee_type='gripper', arm=arm, type='AvoidObs')
        ik_h2 = [bool(v) for v in np.asarray(ik_h2).reshape(-1)]
        valid_h2 = [i for i, ok in enumerate(ik_h2) if ok] or [0, 3, 6, 9]
        reached_h2 = False
        last_h2_exc = None
        for hi2 in valid_h2[:4]:
            try:
                self.reach(hov2_arr[hi2][:3, 3], R_push, label + '_top_hover', arm=arm)
                reached_h2 = True
                break
            except Exception as exc:
                last_h2_exc = exc
        if not reached_h2:
            # If arm is already perched directly above the lid right after Stage 1, move via straight_pose with lid scope briefly relaxed
            scope_h2 = self._lid_contact_scope()
            self.robot.remove_objs_from_obstacle(scope_h2)
            try:
                ok_h2_sp = self.straight_pose(_tcp_at_ang(hover_ang, z_bias=0.065), R_push, label + '_top_hover_sp', step=0.005, arm=arm)
            finally:
                self.robot.add_objs_to_obstacle(scope_h2)
            if not ok_h2_sp:
                raise last_h2_exc

        self._o6_set(arm, 'fist', ramp_chunks=6, ticks_per_chunk=4, settle_s=0.16)
        scope = self._lid_contact_scope()
        self.robot.remove_objs_from_obstacle(scope)
        try:
            start_a = min(-18.0, float(cur_start)) if finite_number(cur_start) else -18.0
            arc_targets = []
            a_val = start_a
            while a_val < -3.0:
                arc_targets.append((round(a_val, 2), 0.0))
                a_val += 3.5
            arc_targets.extend([(-3.0, 0.0), (0.0, 0.0), (0.0, -0.002)])
            for idx, (ang_t, zb) in enumerate(arc_targets):
                cur = self.lid_angle_deg()
                if cur is not None and abs(cur) <= 0.6:
                    break
                if cur is not None and ang_t < float(cur) - 2.0:
                    continue
                ok_step = self.straight_pose(
                    _tcp_at_ang(ang_t, z_bias=zb), R_push,
                    f'{label}_top_push_{idx}', step=0.004, arm=arm)
                self.robot.client.run_step(self._steps(0.20))
                nxt = self.lid_angle_deg()
                self.e.event('lid_top_push_step', phase=label, hand='o6_fist', step=idx,
                             target_angle_deg=ang_t, ok=ok_step, lid_angle_deg=nxt)
                if nxt is not None and abs(nxt) <= 0.6:
                    break
            self.straight_pose(_tcp_at_ang(0.0, z_bias=0.060), R_push, label + '_top_lift', step=0.005, arm=arm)
        finally:
            self.robot.add_objs_to_obstacle(scope)

        self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.50)
        park_tcp = p_ent + R_ent @ np.array([-0.34, -0.14, 0.52], dtype=float)
        self.e.ops.move(self.robot, 'gripper', arm, tcp(park_tcp, R_push), label + '_top_park')
        self.robot.client.run_step(self._steps(0.50))

        cur = self.lid_angle_deg()
        if cur is not None and -2.0 <= cur < -0.15:
            latch = self._run_dynamic_lid_controller(
                'ProjectCentrifugeLidLatch',
                {'max_pull_deg': 2.0, 'target_deg': -0.10, 'omega_deg_s': 15.0, 'max_steps': self._steps(1.0)},
                settle_s=0.6,
            )
            after_l = latch.get('after_deg')
            latch['success'] = bool(finite_number(after_l) and abs(float(after_l)) <= 1.0)
            self.e.event('centrifuge_lid_latch', phase=label, **latch)
        return self.lid_angle_deg()

    def press_lid_shut_from_top(self, label):
        """Push lid from ~-10 deg down to 0 deg: reach OPEN to conservative hover, close AT hover, measure live tip_z."""
        if self.is_o6():
            return self._press_lid_shut_from_top_o6(label)
        arm = self.lid_arm
        # 0. Open gripper BEFORE obstacle-aware reach so fingertips match cuRobo's open collision spheres
        self.robot.open_gripper(arm)
        self._wait_gripper_settled(arm, min_s=0.25)

        f = self.frame()
        R_ent, p_ent = f[:3, :3], f[:3, 3]
        R_push = (
            R_ent
            @ Rotation.from_euler('z', LID_PUSH_YAW_DEG, degrees=True).as_matrix()
            @ np.diag([1.0, -1.0, -1.0])
        )
        px_loc, py_loc = LID_PUSH_LOCAL_XY

        hinge = self.lid_geometry('lid_hinge_local_m', HINGE_LOCAL)
        push_pt_0 = np.array([px_loc, py_loc, 0.3365], dtype=float)

        def _top_point_local(ang_deg, z_bias=0.0):
            R_l = Rotation.from_euler('x', float(ang_deg), degrees=True).as_matrix()
            pt = hinge + R_l @ (push_pt_0 - hinge)
            pt[2] += float(z_bias)
            return pt

        # Conservative closed fingertip length (0.042 m) at +30 mm above -15 deg top point (z_local ~ 0.460 m, GPU1 24/24 CRS mgn +0.55 rad)
        cur_start = self.lid_angle_deg()
        hover_ang = min(-15.0, float(cur_start)) if finite_number(cur_start) else -15.0
        hover_ang = max(-18.0, hover_ang)
        p_hover_tip_w = p_ent + R_ent @ _top_point_local(hover_ang, z_bias=0.030)
        hover_tcp = p_hover_tip_w - R_push[:, 2] * 0.042
        self.reach(hover_tcp, R_push, label + '_top_hover', arm=arm)

        # Close gripper AT hover, wait for fingers to settle, then measure live closed tip_z (sanity-checked against rotated AABB bloat)
        self.robot.close_gripper(arm)
        f1_c, f2_c = self._wait_gripper_settled(arm, min_s=0.40)
        measured_tip_z = None
        try:
            pads_closed = self._gripper_pads(arm)
            mz = pads_closed.get('tip_z_tool_m')
            if finite_number(mz):
                measured_tip_z = float(mz)
        except Exception:
            measured_tip_z = None
        if measured_tip_z is not None and 0.037 <= measured_tip_z <= 0.043:
            tip_z = measured_tip_z
            tip_source = 'live_measured'
        else:
            tip_z = CLOSED_TIP_Z_M
            tip_source = 'rigid_body_fallback'
        self.e.event('lid_top_push_tip_z', phase=label, arm=arm, finger1=f1_c, finger2=f2_c,
                     measured_tip_z_closed_mm=(None if measured_tip_z is None else measured_tip_z * 1000.0),
                     effective_tip_z_closed_mm=tip_z * 1000.0, source=tip_source)

        def _tcp_at_local(pt_local):
            p_tip_w = p_ent + R_ent @ np.asarray(pt_local, dtype=float)
            return p_tip_w - R_push[:, 2] * tip_z

        scope = self._lid_contact_scope()
        self.robot.remove_objs_from_obstacle(scope)
        try:
            # Follow the exact lid hinge arc in 3-deg steps (zero horizontal sliding on sloped lid! GPU1 22-24/24, CRS mgn +0.65..+0.99 rad)
            arc_targets = [(-15.0, 0.0), (-12.0, 0.0), (-9.0, 0.0), (-6.0, 0.0), (-3.0, 0.0), (0.0, 0.0), (0.0, -0.0015)]
            for idx, (ang_t, zb) in enumerate(arc_targets):
                cur = self.lid_angle_deg()
                if cur is not None and abs(cur) <= 0.6:
                    break
                if cur is not None and ang_t < float(cur) - 2.0:
                    continue
                pt_loc = _top_point_local(ang_t, z_bias=zb)
                ok_step = self.straight_pose(
                    _tcp_at_local(pt_loc), R_push,
                    f'{label}_top_push_{idx}', step=0.004, arm=arm)
                self.robot.client.run_step(self._steps(0.20))
                nxt = self.lid_angle_deg()
                self.e.event('lid_top_push_step', phase=label, step=idx,
                             tip_z_closed_mm=float(tip_z) * 1000.0,
                             target_angle_deg=ang_t,
                             z_tip_local_m=float(pt_loc[2]), ok=ok_step, lid_angle_deg=nxt)
                if nxt is not None and abs(nxt) <= 0.6:
                    break
            self.straight_pose(hover_tcp, R_push, label + '_top_lift', step=0.005, arm=arm)
        finally:
            self.robot.add_objs_to_obstacle(scope)

        # Open gripper BEFORE parking so retreat matches cuRobo's open collision spheres
        self.robot.open_gripper(arm)
        self._wait_gripper_settled(arm, min_s=0.25)
        park_tcp = p_ent + R_ent @ np.array([-0.24, -0.10, 0.50], dtype=float)
        self.e.ops.move(self.robot, 'gripper', arm, tcp(park_tcp, R_push), label + '_top_park')
        self.robot.client.run_step(self._steps(0.50))

        cur = self.lid_angle_deg()
        if cur is not None and -2.0 <= cur < -0.15:
            latch = self._run_dynamic_lid_controller(
                'ProjectCentrifugeLidLatch',
                {'max_pull_deg': 2.0, 'target_deg': -0.10, 'omega_deg_s': 15.0, 'max_steps': self._steps(1.0)},
                settle_s=0.6,
            )
            after_l = latch.get('after_deg')
            latch['success'] = bool(finite_number(after_l) and abs(float(after_l)) <= 1.0)
            self.e.event('centrifuge_lid_latch', phase=label, **latch)
        return self.lid_angle_deg()


    def _lid_hand_pose_o6(self, ang_deg, standoff_m=0.0, yaw_deg=-55.0, pt_loc=None):
        f = self.frame()
        R_ent, p_ent = f[:3, :3], f[:3, 3]
        hinge = self.lid_geometry('lid_hinge_local_m', HINGE_LOCAL)
        handle = self.lid_geometry('lid_grasp_local_m', GRASP_HANDLE_LOCAL) if pt_loc is None else np.asarray(pt_loc, dtype=float)
        R_ang = Rotation.from_euler('x', float(ang_deg), degrees=True).as_matrix()
        R_lid = R_ent @ R_ang
        p_h = p_ent + R_ent @ (hinge + R_ang @ (handle - hinge))
        zh_l = R_lid @ (Rotation.from_euler('z', float(yaw_deg), degrees=True).as_matrix() @ np.array([0.0, 1.0, 0.0]))
        xh_l = R_lid @ np.array([0.0, 0.0, 1.0], dtype=float)  # PALM UP: 4 fingers hook under lid, thumb clamps top
        yh_l = np.cross(zh_l, xh_l)
        R_hl = np.column_stack([xh_l, yh_l, zh_l])
        p_ee = (p_h - float(standoff_m) * zh_l) - R_hl @ O6_LID_POCKET_L
        return p_ee, R_hl

    def _grasp_and_drive_lid_o6(self, target_limit, label, goal_deg):
        """O6 palm-up under-hook lid drive (live-5090 proven -15 -> -59 deg & -59 -> -15 deg)."""
        arm = self.lid_arm
        baseline_lid_deg = self.lid_angle_deg()
        if baseline_lid_deg is None or not np.isfinite(baseline_lid_deg):
            self.fail('centrifuge_lid_unobservable', joint=self.lid_joint)

        self.refresh_and_verify_lid_obstacle(
            expected_deg=float(baseline_lid_deg), label=label + '_pre_standoff', tol_deg=2.5)
        self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.10)

        h_loc = O6_LID_CLOSE_HANDLE_LOCAL if target_limit == 'max' else self.lid_geometry('lid_grasp_local_m', GRASP_HANDLE_LOCAL)
        p_st, R_st = self._lid_hand_pose_o6(baseline_lid_deg, standoff_m=LID_STANDOFF_M, yaw_deg=-55.0, pt_loc=h_loc)
        self.reach(p_st, R_st, label + '_standoff', arm=arm)
        self._o6_set(arm, 'hook_edge_open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.10)
        lid_after_standoff = self.lid_angle_deg()
        standoff_delta_deg = None if not finite_number(lid_after_standoff) else float(lid_after_standoff - baseline_lid_deg)
        self.e.event('lid_standoff_trace', phase=label, arm=arm, hand='o6_palm_up',
                     before_deg=float(baseline_lid_deg), after_standoff_deg=lid_after_standoff,
                     delta_vs_baseline_deg=standoff_delta_deg)
        if standoff_delta_deg is not None and abs(standoff_delta_deg) > 1.5:
            self.fail('centrifuge_lid_pushed_during_standoff', phase=label,
                      before_deg=float(baseline_lid_deg), after_standoff_deg=lid_after_standoff,
                      delta_deg=standoff_delta_deg)

        scope = self._lid_contact_scope()
        self.robot.remove_objs_from_obstacle(scope)
        before_rel = baseline_lid_deg
        after_pb = baseline_lid_deg
        try:
            ang_use = float(lid_after_standoff) if finite_number(lid_after_standoff) else float(baseline_lid_deg)
            p_in, R_in = self._lid_hand_pose_o6(ang_use, standoff_m=0.0, yaw_deg=-55.0, pt_loc=h_loc)
            ok_in = self.straight_pose(p_in, R_in, label + '_insert', step=0.003, arm=arm)
            self.robot.client.run_step(self._steps(0.20))
            if not ok_in:
                self.fail('centrifuge_lid_not_reached', phase=label, arm=arm, hand='o6')

            # Gentle 2-stage thumb-first clamp onto 28mm lid shell
            if target_limit == 'max':
                self._o6_set(arm, [1.20, 0.48, 0.15, 0.15, 0.15, 0.15], ramp_chunks=6, ticks_per_chunk=4, settle_s=0.10)
                st_cl = self._o6_set(arm, [1.20, 0.58, 0.85, 0.85, 0.85, 0.85], ramp_chunks=10, ticks_per_chunk=4, settle_s=0.15)
            else:
                self._o6_set(arm, [1.20, 0.42, 0.15, 0.15, 0.15, 0.15], ramp_chunks=6, ticks_per_chunk=4, settle_s=0.10)
                st_cl = self._o6_set(arm, [1.20, 0.48, 0.78, 0.78, 0.78, 0.78], ramp_chunks=10, ticks_per_chunk=4, settle_s=0.15)
            lid_clamped = self.lid_angle_deg()
            self.e.event('lid_o6_clamped', phase=label, arm=arm, target=target_limit,
                         before_deg=ang_use, after_clamp_deg=lid_clamped,
                         active=(st_cl or {}).get('active'))

            direction = -1.0 if target_limit == 'min' else 1.0
            arc_step_deg = 0.25
            seg_step_deg = 5.5 if target_limit == 'min' else 3.5
            stalled = None
            segments = 0
            for seg_idx in range(16):
                cur = self.lid_angle_deg()
                if cur is None or not np.isfinite(cur):
                    stalled = 'angle_unobservable'
                    break
                remaining = (goal_deg - cur) * direction
                if remaining <= 2.0:
                    break
                arc_pos, arc_ori = self._native_lid_arc(target_limit, step_deg=arc_step_deg)
                if arc_pos is None:
                    stalled = 'native_arc_empty'
                    break
                want_deg = min(seg_step_deg, remaining)
                count = min(len(arc_pos), max(2, int(round(want_deg / arc_step_deg)) + 1))
                seg_ok = self._follow_native_arc_prefix(
                    arc_pos[:count], arc_ori[:count], f'{label}_seg{seg_idx}')
                self.robot.client.run_step(self._steps(0.20))
                nxt = self.lid_angle_deg()
                prog = None if nxt is None else (nxt - cur) * direction
                segments += 1
                self.e.event('lid_native_segment', phase=label, hand='o6', segment=seg_idx,
                             from_deg=cur, want_delta_deg=want_deg, actual_deg=nxt,
                             signed_progress_deg=prog, planner_ok=seg_ok, waypoints=count)
                if not seg_ok:
                    if seg_step_deg > 1.5:
                        seg_step_deg = max(1.5, seg_step_deg / 2.0)
                        continue
                    stalled = 'planner_rejected'
                    break
                if prog is None or prog < 0.5:
                    stalled = 'no_progress'
                    break
            after_drive = self.lid_angle_deg()
            if target_limit == 'min' and finite_number(after_drive) and -58.0 < float(after_drive) < -48.0:
                ee_nudge = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                f_nudge = self.frame()
                for dn in (np.array([0.0, 0.022, 0.032]), np.array([0.0, 0.015, 0.022])):
                    try:
                        if self.straight_pose(ee_nudge[:3, 3] + f_nudge[:3, :3] @ dn, ee_nudge[:3, :3], label + '_top_nudge', step=0.004, arm=arm):
                            self.robot.client.run_step(self._steps(0.20))
                            break
                    except Exception:
                        pass
                after_drive = self.lid_angle_deg()
            self.e.event('lid_drive_post', phase=label, hand='o6', target=target_limit, arm=arm,
                         goal_deg=goal_deg, after_deg=after_drive, segments=segments, stalled=stalled)

            before_rel = after_drive
            self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.50)
            # ALWAYS pull off left lid edge horizontally / slightly DOWN (-Z) so palm-up hand NEVER lifts lid back open!
            f_pb = self.frame()
            pb_cands = (
                (
                    np.array([-0.125, -0.095, -0.015]),
                    np.array([-0.110, -0.080, -0.012]),
                    np.array([-0.095, -0.065, -0.010]),
                    np.array([-0.080, -0.050, -0.005]),
                )
                if target_limit == 'max'
                else (
                    # Opening to -65 deg: pull PURELY off the -X left edge (+Y/+Z gentle up) so thumb NEVER yanks lid back toward -50 deg!
                    np.array([-0.095,  0.015,  0.015]),
                    np.array([-0.085,  0.010,  0.010]),
                    np.array([-0.075,  0.005,  0.005]),
                    np.array([-0.065,  0.000,  0.000]),
                )
            )
            for pb_i, d_loc in enumerate(pb_cands):
                ee = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                pullback = ee[:3, 3] + f_pb[:3, :3] @ d_loc
                try:
                    if self.straight_pose(pullback, ee[:3, :3], f'{label}_pullback_h{pb_i}', step=0.005, arm=arm):
                        break
                except Exception:
                    pass
            # Tuck fingers into compact fist (+75mm clearance) so retreat NEVER brushes lid!
            self._o6_set(arm, 'fist', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.10)
            ee_c = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
            if target_limit == 'max':
                # Extra clear pull to x_local=-0.34 while scope is still relaxed so _park_left_arm_clear finishes in 3s!
                clear_pt = f_pb[:3, 3] + f_pb[:3, :3] @ np.array([-0.34, -0.14, 0.48], dtype=float)
                try:
                    self.straight_pose(clear_pt, ee_c[:3, :3], f'{label}_pullback_clear', step=0.006, arm=arm)
                except Exception:
                    pass
            else:
                # Merge proven pb_extra [-55,-45,-20]mm right into open pullback -> saves 4-5 min on s01 & s09!
                try:
                    self.straight_pose(ee_c[:3, 3] + f_pb[:3, :3] @ np.array([-0.055, -0.045, -0.020]), ee_c[:3, :3], f'{label}_pullback_extra', step=0.005, arm=arm)
                except Exception:
                    pass
            self.robot.client.run_step(self._steps(0.15))
            after_pb = self.lid_angle_deg()
        finally:
            self.robot.add_objs_to_obstacle(scope)

        self.refresh_and_verify_lid_obstacle(
            expected_deg=after_pb, label=label + '_before_park', tol_deg=3.0)
        self._park_left_arm_clear(label, before_rel, after_pb)
        return self.lid_angle_deg()

    def grasp_and_drive_lid(self, target_limit, label, goal_deg):
        """Native atomic lid drive: pre-stage clear -> standoff (lid IN cuRobo) -> live-tracked 5-seg insert -> close -> probe -> native arc -> release."""
        if self.is_o6():
            return self._grasp_and_drive_lid_o6(target_limit, label, goal_deg)
        arm = self.lid_arm
        baseline_lid_deg = self.lid_angle_deg()
        if baseline_lid_deg is None or not np.isfinite(baseline_lid_deg):
            self.fail('centrifuge_lid_unobservable', joint=self.lid_joint)

        # 0. Ensure cuRobo lid obstacle matches live lid angle BEFORE any obstacle-aware motion (critical on retries!)
        self.refresh_and_verify_lid_obstacle(
            expected_deg=float(baseline_lid_deg), label=label + '_pre_standoff', tol_deg=2.0)

        # 1a. Open gripper & pre-stage to proven front-left clearing point [-0.34, -0.42, 1.25]
        #     (moves OUTWARD away from centrifuge front/lid so wide 150 mm open jaws never brush the lid corner!)
        self.robot.open_gripper(arm)
        self._wait_gripper_settled(arm, min_s=0.25)
        self._measure_tcp_offset(arm)

        f = self.frame()
        R_ent, p_ent = f[:3, :3], f[:3, 3]
        R_stage_fl = (
            R_ent
            @ Rotation.from_euler('zyx', KEY_LID_APPROACH_DEG, degrees=True).as_matrix()
            @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=float)
        )
        p_stage_fl = np.array([-0.34, -0.42, 1.25], dtype=float)
        ee_now0 = np.asarray(self.robot.get_ee_pose(arm)[:3, 3], dtype=float)
        if ee_now0[0] > -0.28 or ee_now0[1] > -0.38 or ee_now0[2] < 1.18:
            self.reach(p_stage_fl, R_stage_fl, label + '_stage_fl', arm=arm)
        lid_after_prestage = self.lid_angle_deg()

        # 1b. Move from safe front-left clearing point to standoff WITH lid STILL IN cuRobo
        pos, ori = self.handle_pose(baseline_lid_deg)
        standoff_pos = pos - LID_STANDOFF_M * ori[:, 2]
        standoff_tcp = self._grasp_tcp_pose(standoff_pos, ori, arm)
        self.reach(standoff_tcp, ori, label + '_standoff', arm=arm)
        lid_after_standoff = self.lid_angle_deg()

        # 2. Measure live pad gap and jaw alignment at standoff using LIVE lid angle (never stale!)
        cur_angle = lid_after_standoff if finite_number(lid_after_standoff) else baseline_lid_deg
        pads_open = self._gripper_pads(arm)
        R_lid = self.frame()[:3, :3] @ Rotation.from_euler('x', cur_angle, degrees=True).as_matrix()
        lid_z = R_lid[:, 2]
        axis = pads_open.get('closing_axis')
        align_deg = None
        if axis is not None:
            align_deg = float(np.degrees(np.arccos(np.clip(abs(float(axis @ lid_z)), -1.0, 1.0))))
        standoff_delta_deg = None if not finite_number(lid_after_standoff) else float(lid_after_standoff - baseline_lid_deg)
        self.e.event('lid_standoff_trace', phase=label, arm=arm,
                     before_deg=float(baseline_lid_deg),
                     after_prestage_deg=lid_after_prestage,
                     after_standoff_deg=lid_after_standoff,
                     delta_vs_baseline_deg=standoff_delta_deg)
        self.e.event('lid_jaw_alignment', phase=label, arm=arm,
                     lid_angle_deg=cur_angle,
                     lid_baseline_deg=float(baseline_lid_deg),
                     standoff_delta_deg=standoff_delta_deg,
                     open_inner_gap_mm=(None if pads_open['inner_gap_m'] is None else pads_open['inner_gap_m'] * 1000.0),
                     center_sep_mm=(None if pads_open['center_sep_m'] is None else pads_open['center_sep_m'] * 1000.0),
                     closing_axis_to_lid_z_deg=align_deg)
        if standoff_delta_deg is not None and abs(standoff_delta_deg) > INSERT_LID_DELTA_MAX_DEG:
            self.capture_frame(f'{label}_standoff_aborted')
            self.fail('centrifuge_lid_pushed_during_standoff', phase=label,
                      before_deg=float(baseline_lid_deg),
                      after_prestage_deg=lid_after_prestage,
                      after_standoff_deg=lid_after_standoff,
                      delta_deg=standoff_delta_deg)

        # 3. Exclude ONLY lid ([body1]) during insertion, clamp, native arc, and pullback
        scope = self._lid_contact_scope()
        self.robot.remove_objs_from_obstacle(scope)
        lid_after_remove_obs = self.lid_angle_deg()
        self.e.event('centrifuge_lid_contact_scope', paths=scope, phase=label, arm=arm,
                     lid_after_remove_obs_deg=lid_after_remove_obs)
        try:
            n_ins_segs = 5
            corner_z_curve = []
            lid_delta_curve = []
            gate_triggered = False
            gate_condition = None
            gate_recovered = False
            insert_ok = True

            cz0 = self._lid_corner_z_tcp_mm(arm, lid_after_remove_obs)
            d0 = None if not finite_number(lid_after_remove_obs) else float(lid_after_remove_obs - baseline_lid_deg)
            corner_z_curve.append(None if cz0 is None else round(cz0, 2))
            lid_delta_curve.append(None if d0 is None else round(d0, 3))

            target_tcp = self._grasp_tcp_pose(pos, ori, arm)
            for seg_i in range(1, n_ins_segs + 1):
                # Recompute live handle/target pose from current lid angle on EVERY segment!
                ang_now = self.lid_angle_deg()
                ang_use = float(ang_now) if finite_number(ang_now) else float(baseline_lid_deg)
                pos_live, ori_live = self.handle_pose(ang_use)
                standoff_live = self._grasp_tcp_pose(pos_live - LID_STANDOFF_M * ori_live[:, 2], ori_live, arm)
                target_tcp = self._grasp_tcp_pose(pos_live, ori_live, arm)
                ori = ori_live
                frac = float(seg_i) / float(n_ins_segs)
                seg_goal = standoff_live + frac * (target_tcp - standoff_live)

                seg_ok = self.straight_pose(seg_goal, ori_live, f'{label}_insert_s{seg_i}', step=0.004, arm=arm)
                insert_ok = bool(insert_ok and seg_ok)
                live_lid = self.lid_angle_deg()
                # Gate baseline is ALWAYS baseline_lid_deg (post-pop angle, NOT seg1 angle!)
                d_lid = None if not finite_number(live_lid) else float(live_lid - baseline_lid_deg)
                cz_mm = self._lid_corner_z_tcp_mm(arm, live_lid)
                corner_z_curve.append(None if cz_mm is None else round(cz_mm, 2))
                lid_delta_curve.append(None if d_lid is None else round(d_lid, 3))
                self.e.event('lid_insert_gate', phase=label, arm=arm, segment=seg_i, total_segments=n_ins_segs,
                             ok=seg_ok, corner_z_tcp_mm=cz_mm, throat_gate_z_mm=THROAT_GATE_Z_MM,
                             lid_angle_deg=live_lid, lid_baseline_deg=float(baseline_lid_deg),
                             lid_delta_deg=d_lid)

                # Tier 1 (hard stop): lid pushed > 1.0 deg vs post-pop baseline -> stop immediately & back out 12 mm!
                if d_lid is not None and abs(d_lid) > INSERT_LID_DELTA_MAX_DEG:
                    gate_triggered = True
                    gate_condition = 'lid_angle_delta_gt_1deg'
                    ee_now = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                    self.straight_pose(ee_now[:3, 3] - 0.012 * ee_now[:3, 2], ee_now[:3, :3],
                                       label + '_insert_abort_backout', step=0.004, arm=arm)
                    self.e.event('lid_insert_result', phase=label, arm=arm, insert_ok=False,
                                 cl_ok=False, converged=False,
                                 residual_mm=float(np.linalg.norm(ee_now[:3, 3] - target_tcp)) * 1000.0,
                                 corner_z_curve_mm=corner_z_curve, lid_delta_curve_deg=lid_delta_curve,
                                 final_corner_z_mm=cz_mm, final_lid_delta_deg=d_lid,
                                 gate_triggered=True, gate_condition=gate_condition, gate_recovered=False)
                    self.capture_frame(f'{label}_insert_aborted')
                    self.fail('centrifuge_lid_pushed_during_insert', phase=label,
                              segment=seg_i, lid_delta_deg=d_lid, corner_z_tcp_mm=cz_mm)

                # Tier 2 (directional back-out & re-check): corner_z < THROAT_GATE_Z_MM (-16.5 mm)
                if cz_mm is not None and cz_mm < THROAT_GATE_Z_MM:
                    gate_triggered = True
                    gate_condition = 'throat_depth_lt_gate'
                    ee_now = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                    self.straight_pose(ee_now[:3, 3] - 0.003 * ee_now[:3, 2], ee_now[:3, :3],
                                       label + '_insert_throat_backout', step=0.002, arm=arm)
                    live_lid2 = self.lid_angle_deg()
                    d_lid2 = None if not finite_number(live_lid2) else float(live_lid2 - baseline_lid_deg)
                    cz_mm2 = self._lid_corner_z_tcp_mm(arm, live_lid2)
                    corner_z_curve.append(None if cz_mm2 is None else round(cz_mm2, 2))
                    lid_delta_curve.append(None if d_lid2 is None else round(d_lid2, 3))
                    self.e.event('lid_insert_gate', phase=label, arm=arm, segment=f'{seg_i}_backout',
                                 total_segments=n_ins_segs, corner_z_tcp_mm=cz_mm2, throat_gate_z_mm=THROAT_GATE_Z_MM,
                                 lid_angle_deg=live_lid2, lid_baseline_deg=float(baseline_lid_deg),
                                 lid_delta_deg=d_lid2)
                    if cz_mm2 is not None and cz_mm2 >= THROAT_GATE_Z_MM and (d_lid2 is None or abs(d_lid2) <= INSERT_LID_DELTA_MAX_DEG):
                        gate_recovered = True
                        break
                    self.e.event('lid_insert_result', phase=label, arm=arm, insert_ok=False,
                                 cl_ok=False, converged=False,
                                 residual_mm=float(np.linalg.norm(self.robot.get_ee_pose(arm)[:3, 3] - target_tcp)) * 1000.0,
                                 corner_z_curve_mm=corner_z_curve, lid_delta_curve_deg=lid_delta_curve,
                                 final_corner_z_mm=cz_mm2, final_lid_delta_deg=d_lid2,
                                 gate_triggered=True, gate_condition=gate_condition, gate_recovered=False)
                    self.capture_frame(f'{label}_insert_aborted')
                    self.fail('centrifuge_lid_throat_intrusion', phase=label,
                              segment=seg_i, corner_z_tcp_mm=cz_mm2, throat_gate_z_mm=THROAT_GATE_Z_MM)

            if gate_recovered:
                cl_ok, cl_hist, converged = True, [{'iteration': 0, 'move_ok': True, 'gate_recovered': True}], True
            else:
                cl_ok, cl_hist, converged = self._approach_closed_loop(
                    target_tcp, ori, label + '_approach', tol=0.008, max_iter=3, arm=arm)
            err_mm = float(np.linalg.norm(self.robot.get_ee_pose(arm)[:3, 3] - target_tcp)) * 1000.0
            final_lid = self.lid_angle_deg()
            final_d_lid = None if not finite_number(final_lid) else float(final_lid - baseline_lid_deg)
            final_cz = self._lid_corner_z_tcp_mm(arm, final_lid)
            self.e.event('lid_insert_result', phase=label, arm=arm, insert_ok=insert_ok,
                         cl_ok=cl_ok, converged=converged, residual_mm=err_mm, history=cl_hist,
                         corner_z_curve_mm=corner_z_curve, lid_delta_curve_deg=lid_delta_curve,
                         final_corner_z_mm=final_cz, final_lid_delta_deg=final_d_lid,
                         gate_triggered=gate_triggered, gate_condition=gate_condition, gate_recovered=gate_recovered)
            self.capture_frame(f'{label}_inserted')
            if not (converged or err_mm <= 10.0 or gate_recovered):
                self.fail('centrifuge_lid_not_reached', phase=label, residual_mm=err_mm)

            # 4. Close gripper onto the 28 mm lid plate
            self._close_lid_gripper(arm, label)

            # 5. Short 3-deg native GetRevoluteJointTrajectory probe to prove real physical grip
            direction = -1.0 if target_limit == 'min' else 1.0
            before_probe = self.lid_angle_deg()
            ee_before = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
            lid_p0, lid_q0 = self.robot.get_object_pose(CENTRIFUGE, articulation_part='lid')
            T_lid0 = tcp(np.asarray(lid_p0, float),
                         Rotation.from_quat(np.asarray(lid_q0, float)[[1, 2, 3, 0]]).as_matrix())
            rel_before = np.linalg.inv(T_lid0) @ ee_before

            # Smooth physically-trackable angular rate at 120 Hz FollowTrajectory (1 waypoint/step):
            # 0.25 deg/step = 30 deg/s for closing (prevents wrist-lead wedging), 0.5 deg/step = 60 deg/s for opening.
            arc_step_deg = 0.25 if target_limit == 'max' else 0.50
            arc_pos, arc_ori = self._native_lid_arc(target_limit, step_deg=arc_step_deg)
            if arc_pos is None:
                self.fail('centrifuge_lid_native_arc_unavailable', phase=label, target=target_limit)
            probe_n = min(len(arc_pos), max(2, int(round(3.0 / arc_step_deg)) + 1))  # ~3 deg
            probe_cmd_deg = float(probe_n - 1) * arc_step_deg
            probe_moved = self._follow_native_arc_prefix(
                arc_pos[:probe_n], arc_ori[:probe_n], label + '_probe')
            self.robot.client.run_step(self._steps(0.20))
            after_probe = self.lid_angle_deg()
            ee_after = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
            lid_p1, lid_q1 = self.robot.get_object_pose(CENTRIFUGE, articulation_part='lid')
            T_lid1 = tcp(np.asarray(lid_p1, float),
                         Rotation.from_quat(np.asarray(lid_q1, float)[[1, 2, 3, 0]]).as_matrix())
            rel_after = np.linalg.inv(T_lid1) @ ee_after
            drift_mm = float(np.linalg.norm(rel_after[:3, 3] - rel_before[:3, 3])) * 1000.0
            signed_probe = None if (before_probe is None or after_probe is None) else (after_probe - before_probe) * direction
            probe_passed = bool(
                probe_moved
                and signed_probe is not None
                and signed_probe >= min(1.2, max(0.5, probe_cmd_deg * 0.45))
                and drift_mm <= 6.0
            )
            self.e.event('probe_arc', phase=label, arm=arm, target=target_limit,
                         probe_moved=probe_moved, command_deg=probe_cmd_deg,
                         before_deg=before_probe, after_deg=after_probe,
                         signed_progress_deg=signed_probe, ee_lid_drift_mm=drift_mm,
                         passed=probe_passed)
            if not probe_passed:
                self.fail('centrifuge_lid_grasp_slip', phase=label,
                          signed_progress_deg=signed_probe, ee_lid_drift_mm=drift_mm)

            # 6. Segmented native GetRevoluteJointTrajectory + FollowTrajectory to goal_deg
            seg_step_deg = 5.0 if target_limit == 'max' else 10.0
            stalled = None
            segments = 0
            for seg_idx in range(24):
                cur = self.lid_angle_deg()
                if cur is None or not np.isfinite(cur):
                    stalled = 'angle_unobservable'
                    break
                remaining = (goal_deg - cur) * direction
                if remaining <= 1.5:
                    break
                arc_pos, arc_ori = self._native_lid_arc(target_limit, step_deg=arc_step_deg)
                if arc_pos is None:
                    stalled = 'native_arc_empty'
                    break
                want_deg = min(seg_step_deg, remaining)
                count = min(len(arc_pos), max(2, int(round(want_deg / arc_step_deg)) + 1))
                seg_ok = self._follow_native_arc_prefix(
                    arc_pos[:count], arc_ori[:count], f'{label}_seg{seg_idx}')
                self.robot.client.run_step(self._steps(0.20))
                nxt = self.lid_angle_deg()
                prog = None if nxt is None else (nxt - cur) * direction
                segments += 1
                self.e.event('lid_native_segment', phase=label, segment=seg_idx,
                             from_deg=cur, want_delta_deg=want_deg, actual_deg=nxt,
                             signed_progress_deg=prog, planner_ok=seg_ok, waypoints=count)
                if not seg_ok:
                    if seg_step_deg > 4.0:
                        seg_step_deg = max(4.0, seg_step_deg / 2.0)
                        continue
                    stalled = 'planner_rejected'
                    break
                if prog is None or prog < min(0.8, want_deg * 0.35):
                    stalled = 'no_progress'
                    break
            after_drive = self.lid_angle_deg()
            self.e.event('lid_drive_post', phase=label, target=target_limit, arm=arm,
                         goal_deg=goal_deg, after_deg=after_drive, segments=segments, stalled=stalled)

            # 7a. Release & pull straight back 75 mm along -Z_tcp while lid is excluded
            before_rel = self.lid_angle_deg()
            self.robot.open_gripper(arm)
            self._wait_gripper_settled(arm, min_s=0.25)
            ee = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
            pullback = ee[:3, 3] - 0.075 * ee[:3, 2]
            self.straight_pose(pullback, ee[:3, :3], label + '_pullback', arm=arm)
            self.robot.client.run_step(self._steps(0.25))
            after_pb = self.lid_angle_deg()
        finally:
            self.robot.add_objs_to_obstacle(scope)

        # 7b. Refresh cuRobo with live lid angle BEFORE parking left arm so planner avoids open lid!
        self.refresh_and_verify_lid_obstacle(
            expected_deg=after_pb, label=label + '_before_park', tol_deg=2.5)
        self._park_left_arm_clear(label, before_rel, after_pb)
        return self.lid_angle_deg()

    def _park_left_arm_clear(self, label, before_rel, after_pb):
        arm = self.lid_arm
        park_ok = False
        try:
            ee2 = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
            # Offline GPU1 verified 13/24 CRS-OK far-left park: 14 cm left & 14 cm front of centrifuge, 43 cm from rotor well 0
            f = self.frame()
            park_pos = f[:3, :3] @ np.array([-0.34, -0.14, 0.52], dtype=float) + f[:3, 3]
            if self.is_o6():
                x_loc_now = float((f[:3, :3].T @ (ee2[:3, 3] - f[:3, 3]))[0])
                if x_loc_now <= -0.28:
                    park_ok = True
                else:
                    _yd, _pd, _rd = KEY_LID_APPROACH_DEG
                    _cy, _sy = math.cos(math.radians(_yd)), math.sin(math.radians(_yd))
                    _cp, _sp = math.cos(math.radians(_pd)), math.sin(math.radians(_pd))
                    _z_w = f[:3, :3] @ np.array([-_sy * _cp, _cy * _cp, _sp], dtype=float)
                    R_fl = basis_from_z_and_ref(_z_w, f[:3, :3] @ np.array([0.0, 0.0, 1.0])) @ Rotation.from_euler('z', _rd, degrees=True).as_matrix()
                    park_ok = False
                    for p_lbl, p_pose in ((label + '_retreat_fl', tcp(park_pos, R_fl)), (label + '_retreat_ee', tcp(park_pos, ee2[:3, :3]))):
                        try:
                            if bool(self.e.ops.move(self.robot, 'gripper', arm, p_pose, p_lbl)):
                                park_ok = True
                                break
                        except Exception:
                            pass
                    if not park_ok:
                        lid_sc = self._lid_contact_scope()
                        self.robot.remove_objs_from_obstacle(lid_sc)
                        try:
                            ee3 = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                            try:
                                self.straight_pose(ee3[:3, 3] + f[:3, :3] @ np.array([-0.055, -0.045, -0.020]), ee3[:3, :3], label + '_pb_extra', step=0.005, arm=arm)
                            except Exception:
                                pass
                        finally:
                            self.robot.add_objs_to_obstacle(lid_sc)
                        park_ok = bool(self.e.ops.move(self.robot, 'gripper', arm, tcp(park_pos, R_fl), label + '_retreat_retry'))
                if park_ok:
                    self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.10)
            else:
                park_ok = bool(self.e.ops.move(self.robot, 'gripper', arm, tcp(park_pos, ee2[:3, :3]), label + '_retreat'))
        except Exception as exc:
            self.e.event('lid_release_error', phase=label, error=str(exc)[:160])
        self.robot.client.run_step(self._steps(0.80))
        after = self.lid_angle_deg()
        self.e.event('lid_released', phase=label, arm=arm, park_ok=park_ok,
                     angle_before_release_deg=before_rel,
                     angle_after_pullback_deg=after_pb,
                     angle_after_settle_deg=after)
        if self.is_o6() and not park_ok:
            self.fail('centrifuge_left_arm_park_failed', phase=label, arm=arm, after_pb_deg=after_pb)

    # -------------------------------------------------------- rotor drive
    def rotor_command(self, action, **params):
        request = {'command': 'ProjectCentrifugeRotorDrive', 'root': self.root,
                   'joint': self.rotor_joint, 'action': action, **params}
        try:
            receipt = self.robot.client.command_any(request)
        except Exception as exc:
            receipt = {'success': False, 'error': repr(exc)}
        if not isinstance(receipt, dict):
            receipt = {'success': False, 'response': receipt}
        return request, receipt

    def sample_rotor(self, seconds, interval):
        steps = max(1, int(round(interval / self.physics_dt())))
        count = max(2, int(round(seconds / interval)) + 1)

        def sample():
            return {'sim_time_s': self.sim_time_s(), 'rotor_angle_deg': self.rotor_angle_deg(),
                    'lid_angle_deg': self.lid_angle_deg()}

        samples = [sample()]
        for _ in range(count - 1):
            self.robot.client.run_step(steps)
            samples.append(sample())
        return samples

    def settle_rotor(self):
        contract = self.contract()
        steps = max(1, int(round(STOP_SAMPLE_S / self.physics_dt())))
        needed = max(2, int(np.ceil(contract.ROTOR_STOP_WINDOW_S / STOP_SAMPLE_S)) + 1)
        start_sim = self.sim_time_s()
        deadline = None if start_sim is None else start_sim + contract.ROTOR_STOP_SETTLE_TIMEOUT_S
        deceleration = []
        quiet = []
        previous = {'sim_time_s': start_sim, 'rotor_angle_deg': self.rotor_angle_deg()}
        while True:
            self.robot.client.run_step(steps)
            sample = {'sim_time_s': self.sim_time_s(), 'rotor_angle_deg': self.rotor_angle_deg(),
                      'lid_angle_deg': self.lid_angle_deg()}
            deceleration.append(sample)
            speed = None
            values = (previous['sim_time_s'], previous['rotor_angle_deg'],
                      sample['sim_time_s'], sample['rotor_angle_deg'])
            if all(finite_number(v) for v in values):
                t0, a0, t1, a1 = (float(v) for v in values)
                if t1 > t0:
                    delta = (a1 - a0 + 180.0) % 360.0 - 180.0
                    speed = abs(delta) / (t1 - t0)
            if speed is not None and speed <= contract.ROTOR_STOP_MAX_SPEED_DEG_S:
                quiet.append(sample)
            else:
                quiet = []
            if len(quiet) >= needed and contract.rotor_window(quiet)['settled']:
                return deceleration, quiet, True
            if deadline is not None and finite_number(sample['sim_time_s']) and sample['sim_time_s'] >= deadline:
                return deceleration, quiet, False
            if deadline is None and len(deceleration) >= 100:
                return deceleration, quiet, False
            previous = sample

    def require_rotor_stopped(self, require_stop_evidence=True):
        contract = self.contract()
        samples = self.sample_rotor(contract.ROTOR_OPEN_CHECK_WINDOW_S, OPEN_INTERLOCK_SAMPLE_S)
        window = contract.rotor_window(samples)
        stopped_fact = contract.FACT_STOPPED in self.e.facts
        passed = bool(window['settled'] and (stopped_fact or not require_stop_evidence))
        self.e.event('centrifuge_open_interlock', passed=passed, stopped_fact=stopped_fact,
                     stop_evidence_required=bool(require_stop_evidence),
                     window=window, samples=samples, rotor_joint=self.rotor_joint,
                     phase='open_centrifuge_lid', sim_time_s=self.sim_time_s())
        if not passed:
            self.fail('centrifuge_interlock', reason='rotor not measured stationary before lid open',
                      stopped_fact=stopped_fact, stop_evidence_required=bool(require_stop_evidence),
                      window=window, samples=samples)

    # -------------------------------------------------------- tube transport
    def follow_translation(self, params, position, phase, *, position_step_m=0.0008, position_tol_m=0.008, orientation=None, axisymmetric_z=False, rotation_tol_rad=0.05):
        name = params['object']
        start = (self.robot.get_ee_pose(self.e.arm(params['role']))
                 if name == 'gripper' else self.pose(name))
        target = start.copy()
        target[:3, 3] = position
        if orientation is not None:
            target[:3, :3] = np.asarray(orientation, dtype=float)
        offset = target[:3, 3] - start[:3, 3]
        distance = float(np.linalg.norm(offset))
        rot_angle = float(Rotation.from_matrix(start[:3, :3].T @ target[:3, :3]).magnitude())
        if distance < 0.0001 and rot_angle < 0.002:
            return
        count = max(1, int(np.ceil(distance / 0.075)))
        via = [tcp(start[:3, 3] + offset * (i / count), target[:3, :3])
               for i in range(1, count)]
        self.e.follow_local_pose(params, target, phase, via=via,
                                 position_step_m=position_step_m,
                                 position_tol_m=position_tol_m,
                                 axisymmetric_z=axisymmetric_z,
                                 rotation_tol_rad=rotation_tol_rad)

    def _settle_held_tube(self, name, min_wait_s=1.5, poll_s=0.25, max_extra_polls=12, tol_m=0.0004, min_steps=None):
        """Wait for G2 waist compliance to settle (dt-aware for 120 Hz PhysX) until 2 consecutive polls move < tol_m."""
        dt = max(1e-4, float(self.physics_dt()))
        init_steps = int(min_steps) if min_steps is not None else max(15, int(round(float(min_wait_s) / dt)))
        poll_steps = max(10, int(round(float(poll_s) / dt)))
        if init_steps > 0:
            self.robot.client.run_step(init_steps)
        prev = self.pose(name)
        quiet_streak = 0
        for _ in range(int(max_extra_polls)):
            self.robot.client.run_step(poll_steps)
            cur = self.pose(name)
            if float(np.linalg.norm(cur[:3, 3] - prev[:3, 3])) < float(tol_m):
                quiet_streak += 1
                if quiet_streak >= 2:
                    return cur
            else:
                quiet_streak = 0
            prev = cur
        return prev

    def move_tube_to_slot(self, params):
        """Clear source vertically, settle waist, translate over slot, closed-loop upright fine-align, then coaxial descend."""
        contract = self.contract()
        name = params['object']
        reference = params['target']
        target, _ = self.e.geometry.target(reference, name)
        source_reference = contract.RACK_TARGET if reference == contract.ROTOR_TARGET else contract.ROTOR_TARGET
        source, _ = self.e.geometry.target(source_reference, name)
        source_axis, target_axis = source[:3, 2], target[:3, 2]
        if min(source_axis[2], target_axis[2]) <= 0.9:
            self.fail('centrifuge_slot_axis_not_upright', target=reference)

        def _upright_rotation(rot_mat):
            side = rot_mat[:, 0] - target_axis * float(rot_mat[:, 0] @ target_axis)
            norm = float(np.linalg.norm(side))
            if norm < 0.1:
                side = rot_mat[:, 1] - target_axis * float(rot_mat[:, 1] @ target_axis)
                norm = float(np.linalg.norm(side))
                if norm < 0.1:
                    self.fail('centrifuge_held_tube_orientation_invalid', target=reference)
                y_ax = side / norm
                return np.column_stack((np.cross(y_ax, target_axis), y_ax, target_axis))
            side = side / norm
            return np.column_stack((side, np.cross(target_axis, side), target_axis))

        cabinet, rack = self.frame(), self.pose(contract.RACK)
        metadata = self.metadata()
        deck = metadata.get('rotor_deck_top_local_m', 0.297)
        plate = metadata.get('rack_plate_top_m', 0.0784)
        tip = self.pose(name)
        transit_z = max(cabinet[2, 3] + cabinet[2, 2] * deck + 0.025,
                        rack[2, 3] + rack[2, 2] * plate + 0.025, tip[2, 3])
        rise = (transit_z - tip[2, 3]) / source_axis[2]

        # Coaxial vertical extraction: relax ONLY source slot body (rotor or rack), restoring immediately in finally.
        src_scope = self._slot_contact_scope(source_reference)
        if src_scope:
            self.robot.remove_objs_from_obstacle(src_scope)
        raise_goal = tip[:3, 3] + rise * source_axis
        try:
            if self.is_o6() and reference == contract.RACK_TARGET:
                # Never spin wrist right next to open -64 deg lid (n29 rule): vertical then gentle +X clear lift past transit_z!
                arm_r = self.e.arm(params['role'])
                for _l_iter in range(4):
                    cur_tz = float(self.pose(name)[2, 3])
                    rem_z = float(transit_z) - cur_tz
                    if rem_z <= 0.002:
                        break
                    ee_r0 = np.asarray(self.robot.get_ee_pose(arm_r), dtype=float)
                    step_up = min(0.065, rem_z + 0.020)
                    moved_up = False
                    for _dx, _dy in ((0.0, 0.0), (0.045, 0.0), (0.065, -0.020), (0.085, -0.035)):
                        if self.straight_pose(ee_r0[:3, 3] + np.array([_dx, _dy, step_up], dtype=float), ee_r0[:3, :3], f'centrifuge_raise_clear_of_source_{_l_iter}', step=0.002, arm=arm_r):
                            self.robot.client.run_step(self._steps(0.20))
                            moved_up = True
                            break
                    if not moved_up:
                        break
                if float(self.pose(name)[2, 3]) < float(transit_z) - 0.002:
                    from skill_executor import SkillFailure
                    raise SkillFailure('local_waypoint_plan_or_tracking_failed', {'phase': 'centrifuge_raise_clear_of_source', 'tube_z': float(self.pose(name)[2, 3]), 'transit_z': float(transit_z)})
            else:
                self.follow_translation(params, raise_goal,
                                        'centrifuge_raise_clear_of_source',
                                        position_step_m=0.004, position_tol_m=0.020,
                                        axisymmetric_z=True,
                                        rotation_tol_rad=float(np.deg2rad(8.0)))
        except Exception as raise_exc:
            from skill_executor import SkillFailure
            if not self.is_o6() or not isinstance(raise_exc, SkillFailure) or raise_exc.kind not in (
                'local_waypoint_plan_or_tracking_failed', 'native_action_failed_before_rollback'
            ):
                raise
            self.e.event('centrifuge_raise_fallback', target=reference, reason=raise_exc.kind, details=raise_exc.details)
            # First lift coaxially clear of rack/rotor bore (+120mm, well inside fast 0.007s IK range), then let cuRobo rotate wrist yaw cleanly to transit_z!
            mid_rise = min(float(rise), 0.120)
            if mid_rise > 0.020:
                try:
                    self.follow_translation(params, tip[:3, 3] + mid_rise * source_axis,
                                            'centrifuge_raise_clear_mid',
                                            position_step_m=0.004, position_tol_m=0.020,
                                            axisymmetric_z=True,
                                            rotation_tol_rad=float(np.deg2rad(8.0)))
                except Exception:
                    pass
            arm = self.e.arm(params['role'])
            cur_t = self.pose(name)
            base_rot = _upright_rotation(cur_t[:3, :3])
            ht_r = self.e.held_transforms.get(params['role'])
            inv_ht_r = np.linalg.inv(ht_r) if ht_r is not None else None
            # Score yaws that have IK at BOTH raise_goal AND target hover so translate_over_slot & lower succeed smoothly!
            all_dys = (135, 150, 165, 120, 180, 90, 60, 30, 0, -30, -60, -90, -120, -150)
            if inv_ht_r is not None:
                hov_est = target[:3, 3] + ((float(raise_goal[2]) - float(target[2, 3])) / float(target_axis[2])) * target_axis
                ee_r_cands = np.asarray([
                    tcp(raise_goal, Rotation.from_rotvec(float(np.deg2rad(dy)) * target_axis).as_matrix() @ base_rot) @ inv_ht_r
                    for dy in all_dys
                ])
                ee_h_cands = np.asarray([
                    tcp(hov_est, Rotation.from_rotvec(float(np.deg2rad(dy)) * target_axis).as_matrix() @ base_rot) @ inv_ht_r
                    for dy in all_dys
                ])
                ik_r, _ = self.robot.robot.solve_ik(ee_r_cands, ee_type='gripper', arm=arm, type='AvoidObs')
                ik_h, _ = self.robot.robot.solve_ik(ee_h_cands, ee_type='gripper', arm=arm, type='AvoidObs')
                ik_r = [bool(v) for v in np.asarray(ik_r).reshape(-1)]
                ik_h = [bool(v) for v in np.asarray(ik_h).reshape(-1)]
                both_dys = tuple(dy for dy, a, b in zip(all_dys, ik_r, ik_h) if a and b)
                only_r = tuple(dy for dy, a, b in zip(all_dys, ik_r, ik_h) if a and not b)
                dy_tiers = [both_dys[:3], both_dys[3:], only_r] if both_dys else [only_r or all_dys]
            else:
                dy_tiers = [(150, 165, 135, 120, 180), (90, 60, 30, 0), (-30, -60, -90, -120, -150)]
            moved_raise = False
            for dy_tier in dy_tiers:
                if not dy_tier:
                    continue
                raise_cands = np.asarray([
                    tcp(raise_goal, Rotation.from_rotvec(float(np.deg2rad(dy)) * target_axis).as_matrix() @ base_rot)
                    for dy in dy_tier
                ])
                if self.e.ops.move(self.robot, name, arm, raise_cands, 'centrifuge_raise_clear_of_source_curobo'):
                    moved_raise = True
                    break
            if not moved_raise:
                raise raise_exc
        finally:
            if src_scope:
                self.robot.add_objs_to_obstacle(src_scope)
        tip = self._settle_held_tube(name, min_wait_s=1.2)

        if tip[2, 3] < transit_z - 0.008:
            self.fail('centrifuge_tube_not_clear_for_transport', height_m=float(tip[2, 3]))
        if (not (self.is_o6() and reference == contract.RACK_TARGET)) and (tip[:3, 2] @ target_axis < np.cos(np.deg2rad(2))):
            upright = _upright_rotation(tip[:3, :3])
            try:
                self.e.follow_local_pose(params, tcp(tip[:3, 3], upright),
                                         'centrifuge_align_tube_orientation_in_clearance',
                                         free_space_rotation=True)
                tip = self._settle_held_tube(name, min_wait_s=0.8)
            except Exception as align_exc:
                from skill_executor import SkillFailure
                if not isinstance(align_exc, SkillFailure) or align_exc.kind not in (
                    'local_waypoint_plan_or_tracking_failed', 'native_action_failed_before_rollback'
                ):
                    raise
                self.e.event('centrifuge_align_in_clearance_skipped', target=reference,
                             reason=align_exc.kind, details=align_exc.details)
                tip = self.pose(name)

        # Free-space horizontal transit with ALL obstacles active; single smooth continuous flight (zero mid-air brake jerk!)
        hover_z = float(tip[2, 3] - target[2, 3]) / target_axis[2]
        hover = target[:3, 3] + hover_z * target_axis
        if self.is_o6() and reference == contract.RACK_TARGET:
            # Choose a rack-arrival yaw whose ENTIRE vertical column (hover -> 0.085 -> 0.008) has IK margin
            # and keeps the right wrist in the natural s02 sweet spot (+X/+Y behind tube_1, NEVER directly over tube_1!).
            arm = self.e.arm(params['role'])
            base_rot = _upright_rotation(tip[:3, :3])
            T_ee_in_tube = np.linalg.inv(tip) @ np.asarray(self.robot.get_ee_pose(arm), dtype=float)
            dy_grid = list(range(-180, 180, 15))
            cands_tube_hi, cands_ee_hi, cands_ee_mid, cands_ee_lo = [], [], [], []
            for dy in dy_grid:
                R_dy = Rotation.from_rotvec(float(np.deg2rad(dy)) * target_axis).as_matrix() @ base_rot
                T_hi = tcp(hover, R_dy)
                T_mid = tcp(target[:3, 3] + 0.085 * target_axis, R_dy)
                T_lo = tcp(target[:3, 3] + 0.005 * target_axis, R_dy)
                cands_tube_hi.append(T_hi)
                cands_ee_hi.append(T_hi @ T_ee_in_tube)
                cands_ee_mid.append(T_mid @ T_ee_in_tube)
                cands_ee_lo.append(T_lo @ T_ee_in_tube)
            ik_hi, _ = self.robot.robot.solve_ik(np.asarray(cands_ee_hi), ee_type='gripper', arm=arm, type='AvoidObs')
            ik_hi = [bool(v) for v in np.asarray(ik_hi).reshape(-1)]
            rack_scope = self._slot_contact_scope(reference)
            if rack_scope:
                self.robot.remove_objs_from_obstacle(rack_scope)
            try:
                ik_mid, _ = self.robot.robot.solve_ik(np.asarray(cands_ee_mid), ee_type='gripper', arm=arm, type='AvoidObs')
                ik_mid = [bool(v) for v in np.asarray(ik_mid).reshape(-1)]
                ik_lo, _ = self.robot.robot.solve_ik(np.asarray(cands_ee_lo), ee_type='gripper', arm=arm, type='AvoidObs')
                ik_lo = [bool(v) for v in np.asarray(ik_lo).reshape(-1)]
            finally:
                if rack_scope:
                    self.robot.add_objs_to_obstacle(rack_scope)
            sweet_xy = target[:2, 3] + np.array([0.020, 0.040], dtype=float)
            tube1_xy = target[:2, 3] + np.array([0.035, 0.000], dtype=float)
            valid_idx = [i for i, (a, b, c) in enumerate(zip(ik_hi, ik_mid, ik_lo)) if a and b and c]
            if not valid_idx:
                valid_idx = [i for i, (a, b) in enumerate(zip(ik_hi, ik_mid)) if a and b]
            if not valid_idx:
                valid_idx = [i for i, a in enumerate(ik_hi) if a]
            def _rack_rank_cost(i):
                exy = cands_ee_lo[i][:2, 3]
                t1_pen = 0.25 if (float(np.linalg.norm(exy - tube1_xy)) < 0.032 and float(exy[1]) < float(target[1, 3]) + 0.015) else 0.0
                return float(np.linalg.norm(exy - sweet_xy)) + 0.0004 * abs(dy_grid[i]) + t1_pen
            valid_idx.sort(key=_rack_rank_cost)
            ranked_tube = np.asarray([cands_tube_hi[i] for i in valid_idx]) if valid_idx else np.asarray(cands_tube_hi)
            self.e.event('centrifuge_o6_rack_hover_rank', n_all3=sum(1 for a, b, c in zip(ik_hi, ik_mid, ik_lo) if a and b and c),
                         top_dy=(None if not valid_idx else dy_grid[valid_idx[0]]),
                         top_ee_lo_xy=(None if not valid_idx else [round(float(v), 4) for v in cands_ee_lo[valid_idx[0]][:2, 3]]))
            moved_rack = False
            for batch in (ranked_tube[:2], ranked_tube[:6], ranked_tube):
                if len(batch) and self.e.ops.move(self.robot, name, arm, batch, 'centrifuge_translate_over_slot_curobo'):
                    moved_rack = True
                    break
            if not moved_rack:
                self.fail('centrifuge_motion_failed', phase='centrifuge_translate_over_slot_curobo', target=reference)
        else:
            try:
                self.follow_translation(
                    params, hover, 'centrifuge_translate_over_slot',
                    position_step_m=0.004,
                    position_tol_m=(0.040 if self.is_o6() else 0.025),
                )
            except Exception as trans_exc:
                from skill_executor import SkillFailure
                if not isinstance(trans_exc, SkillFailure) or trans_exc.kind not in ('local_waypoint_plan_or_tracking_failed', 'native_action_failed_before_rollback'):
                    raise
                self.e.event('centrifuge_translate_fallback', target=reference,
                             reason=trans_exc.kind, details=trans_exc.details)
                arm = self.e.arm(params['role'])
                base_rot = _upright_rotation(tip[:3, :3])
                hover_cands = np.asarray([
                    tcp(hover, Rotation.from_rotvec(float(np.deg2rad(dy)) * target_axis).as_matrix() @ base_rot)
                    for dy in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)
                ])
                if not self.e.ops.move(self.robot, name, arm, hover_cands, 'centrifuge_translate_over_slot_curobo'):
                    raise

        # Wait until G2 waist settles (120 Hz dt-aware), then closed-loop upright fine align (no orientation ratchet!)
        tip = self._settle_held_tube(name, min_wait_s=1.8, poll_s=0.25, max_extra_polls=12, tol_m=0.0004)
        if self.is_o6():
            # Refresh live soft-finger held_transform after transit so fine_align converges in 1 step instead of fighting stale s10 slip!
            self.e.held_transforms[params['role']] = np.linalg.inv(np.asarray(self.robot.get_ee_pose(self.e.arm(params['role'])), dtype=float)) @ tip
        upright_rot = _upright_rotation(tip[:3, :3])
        trim_lat = np.zeros(3, dtype=float)
        centre_error = 999.0
        tilt_deg = 999.0
        axial_height = 0.0
        for align_iter in range(6):
            offset = tip[:3, 3] - target[:3, 3]
            axial_height = float(offset @ target_axis)
            lat_err_vec = offset - axial_height * target_axis
            centre_error = float(np.linalg.norm(lat_err_vec))
            tilt_deg = float(np.degrees(np.arccos(np.clip(float(tip[:3, 2] @ target_axis), -1.0, 1.0))))
            self.e.event(
                'centrifuge_slot_align_check', target=reference, iteration=align_iter,
                lateral_error_mm=centre_error * 1000.0,
                tilt_deg=tilt_deg,
                lateral_err_vec_mm=(lat_err_vec * 1000.0).tolist(),
                trim_lat_mm=(trim_lat * 1000.0).tolist(),
                axial_height_m=axial_height,
            )
            if ((centre_error <= (0.0025 if self.is_o6() else 0.002)) and (tilt_deg <= 2.5)) or align_iter == 5:
                break
            if align_iter > 0:
                # Waist is settled; damped gain (0.60 for soft O6 fingers, 0.85 for rigid 90D) eliminates static offset monotonically without bounce
                trim_lat = trim_lat - (0.60 if self.is_o6() else 0.85) * lat_err_vec
                trim_cap = 0.035 if self.is_o6() else 0.015
                trim_norm = float(np.linalg.norm(trim_lat))
                if trim_norm > trim_cap:
                    trim_lat = trim_lat * (trim_cap / trim_norm)
            cmd_hover = target[:3, 3] + axial_height * target_axis + trim_lat
            _d_fa = float(np.linalg.norm(cmd_hover - tip[:3, 3]))
            _n_fa = max(1, int(np.ceil(_d_fa / 0.070)))
            _via_fa = [tcp(tip[:3, 3] + (cmd_hover - tip[:3, 3]) * (_k / _n_fa), upright_rot) for _k in range(1, _n_fa)]
            self.e.follow_local_pose(
                params, tcp(cmd_hover, upright_rot), f'centrifuge_fine_align_over_slot_{align_iter}',
                via=_via_fa, position_step_m=0.0015, position_tol_m=(0.045 if self.is_o6() else 0.020),
                rotation_tol_rad=(0.18 if self.is_o6() else 0.05),
                free_space_rotation=bool(self.is_o6()),
            )
            tip = self._settle_held_tube(name, min_wait_s=1.0, poll_s=0.25, max_extra_polls=8, tol_m=0.0004)

        if centre_error > (0.0055 if self.is_o6() else 0.003) or tilt_deg > 3.0:
            self.fail('centrifuge_tube_not_aligned_above_slot', target=reference,
                      lateral_error_m=centre_error, tilt_deg=tilt_deg)

        # Carry learned static PD trim_lat + locked upright orientation throughout coaxial vertical insertion.
        # Relax ONLY the single target slot mesh (rotor or rack); keep cabinet, console, bowl, and lid active!
        desc_end_h = (0.022 if self.is_o6() else 0.036) if reference == contract.RACK_TARGET else (0.010 if self.is_o6() else 0.003)
        desc_start_h = max(desc_end_h, axial_height - 0.005)
        via_pts = []
        if axial_height > 0.010 and float(np.linalg.norm(trim_lat)) > 0.0002:
            via_pts.append(tcp(target[:3, 3] + desc_start_h * target_axis + trim_lat, upright_rot))
        rem_dist = max(0.0, desc_start_h - desc_end_h)
        n_legs = max(1, int(np.ceil(rem_dist / 0.075)))
        for i in range(1, n_legs):
            h = desc_start_h - rem_dist * (i / n_legs)
            via_pts.append(tcp(target[:3, 3] + h * target_axis + trim_lat, upright_rot))
        endpoint_pose = tcp(target[:3, 3] + desc_end_h * target_axis + trim_lat, upright_rot)

        dst_scope = self._slot_contact_scope(reference)
        self.e.event('centrifuge_slot_insert_scope', target=reference, excluded=dst_scope,
                     lateral_error_mm=centre_error * 1000.0, tilt_deg=tilt_deg,
                     axial_height_m=axial_height)
        if dst_scope:
            self.robot.remove_objs_from_obstacle(dst_scope)
        try:
            if self.is_o6():
                # 2-stage laser-straight EE descent with INTEGRAL ee_cmd trim (eliminates 2.5mm PD sag -> <0.7mm entry into 0.79mm-clearance rack hole!)
                arm_l = self.e.arm(params['role'])
                mouth_h = 0.105 if reference == contract.ROTOR_TARGET else 0.085
                ee_s0 = np.asarray(self.robot.get_ee_pose(arm_l), dtype=float)
                ee_rot_l = ee_s0[:3, :3].copy()
                ee_cmd_cur = ee_s0[:3, 3].copy()
                if axial_height > mouth_h + 0.008:
                    dz1 = axial_height - mouth_h
                    n_sub = max(1, int(math.ceil(dz1 / 0.025)))
                    for _si in range(n_sub):
                        ee_cmd_cur = ee_cmd_cur - (dz1 / n_sub) * target_axis
                        self.straight_pose(ee_cmd_cur, ee_rot_l, f'centrifuge_lower_to_cup_mouth_{_si}', step=0.0015, arm=arm_l)
                    tip_m = self._settle_held_tube(name, min_wait_s=0.45)
                    off_m = tip_m[:3, 3] - target[:3, 3]
                    ax_m = float(off_m @ target_axis)
                    lat_m = off_m - ax_m * target_axis
                    lat_err_m = float(np.linalg.norm(lat_m))
                    tilt_m = float(np.degrees(np.arccos(np.clip(float(tip_m[:3, 2] @ target_axis), -1.0, 1.0))))
                    self.e.event('centrifuge_o6_cup_mouth_check', target=reference, lateral_error_mm=lat_err_m * 1000.0, tilt_deg=tilt_m, axial_height_m=ax_m, tube_xyz=tip_m[:3, 3].tolist())
                    trim_tol = 0.00055 if reference == contract.RACK_TARGET else 0.0015
                    for _cm_i in range(5):
                        if not (trim_tol < lat_err_m < 0.045):
                            break
                        ee_cmd_cur = ee_cmd_cur - 0.60 * lat_m
                        self.straight_pose(ee_cmd_cur, ee_rot_l, f'centrifuge_o6_cup_mouth_trim_{_cm_i}', step=0.001, arm=arm_l)
                        tip_m = self._settle_held_tube(name, min_wait_s=0.45)
                        off_m = tip_m[:3, 3] - target[:3, 3]
                        ax_m = float(off_m @ target_axis)
                        lat_m = off_m - ax_m * target_axis
                        lat_err_m = float(np.linalg.norm(lat_m))
                        self.e.event('centrifuge_o6_cup_mouth_trim_check', target=reference, iter=_cm_i, lateral_error_mm=lat_err_m * 1000.0, axial_height_m=ax_m)
                else:
                    tip_m = self.pose(name)
                    ax_m = float((tip_m[:3, 3] - target[:3, 3]) @ target_axis)
                if reference == contract.RACK_TARGET:
                    # 50mL Falcon tube barrel (r=13.97mm) starts at +16mm above tip -> hits 0.0784m rack top ring (0.79mm clearance) at axial=0.0624m!
                    # Stage A: Lower 14mm into conical guide zone (0.083 -> 0.068m, tip inside bore while barrel shoulder is STILL +5.6mm clear above rim!),
                    #          then center the BARREL SHOULDER (+20mm along tube axis) to <=0.45mm so <0.15mm PD drift remains across the rim!
                    # Stage B: Slide 18mm cleanly through the top plate (0.068 -> 0.050m) and verify BOTH ax<=0.055 AND lat<=2.5mm AND tilt<=4.5deg!
                    # Stage C: Descend smoothly inside bore in safe capped steps (0.036 -> 0.022 -> desc_end_h=0.008m), aborting early if tilt/lat spikes!
                    def _rack_meas():
                        t_now = self._settle_held_tube(name, min_wait_s=0.25)
                        o_tip = t_now[:3, 3] - target[:3, 3]
                        a_now = float(o_tip @ target_axis)
                        l_tip = o_tip - a_now * target_axis
                        p_sh = t_now[:3, 3] + 0.016 * t_now[:3, 2]
                        o_sh = p_sh - target[:3, 3]
                        l_sh = o_sh - float(o_sh @ target_axis) * target_axis
                        # Exact radial offset of tube centerline AT the rack top plate (z=0.0734m):
                        s_pl = max(0.0, min(0.095, 0.0734 - a_now))
                        o_pl = (t_now[:3, 3] + s_pl * t_now[:3, 2]) - target[:3, 3]
                        l_pl = float(np.linalg.norm(o_pl - float(o_pl @ target_axis) * target_axis))
                        tlt_now = float(np.degrees(np.arccos(np.clip(float(t_now[:3, 2] @ target_axis), -1.0, 1.0))))
                        return t_now, a_now, l_tip, l_sh, l_pl, tlt_now

                    def _clamp_cmd(max_lag=0.008):
                        nonlocal ee_cmd_cur
                        ee_l = np.asarray(self.robot.get_ee_pose(arm_l), dtype=float)[:3, 3]
                        ee_cmd_cur = ee_l + np.clip(ee_cmd_cur - ee_l, -max_lag, max_lag)
                        return ee_l

                    ok_d2 = True
                    tip_m, ax_m, lat_m, lat_sh, pl_err, tilt_m = _rack_meas()
                    # 1) Go to pre-shoulder height 0.0645m (conical tip inside hole, barrel shoulder +2.1mm above 0.0624m rim -> ~0mm drift across rim!)
                    if ax_m > 0.0665:
                        dz_pre = min(0.024, ax_m - 0.0645)
                        ee_cmd_cur = ee_cmd_cur - dz_pre * target_axis
                        ok_d2 = ok_d2 and self.straight_pose(ee_cmd_cur, ee_rot_l, 'centrifuge_o6_rack_pre_shoulder_0', step=0.001, arm=arm_l)
                        tip_m, ax_m, lat_m, lat_sh, pl_err, tilt_m = _rack_meas()
                    for _e_try in range(4):
                        if ax_m <= 0.0608 and pl_err <= 0.0030 and tilt_m <= 16.0:
                            break
                        # 2) Fine-center EXACT BARREL SHOULDER (+16mm above tip) right +2.1mm above the rim (constant Z, ZERO gravity staircase!)
                        for _st_i in range(4):
                            sh_err = float(np.linalg.norm(lat_sh))
                            self.e.event('centrifuge_o6_rack_shoulder_trim_check', try_idx=_e_try, iter=_st_i, axial_height_m=ax_m,
                                         tip_lat_mm=float(np.linalg.norm(lat_m)) * 1000.0, shoulder_lat_mm=sh_err * 1000.0, plate_lat_mm=pl_err * 1000.0, tilt_deg=tilt_m)
                            if ax_m <= 0.0615 or sh_err <= 0.00040 or sh_err >= 0.025:
                                break
                            step_sh = np.clip(-(0.85 if _e_try > 0 else 0.65) * lat_sh, -0.006, 0.006)
                            ee_cmd_cur = ee_cmd_cur + step_sh
                            self.straight_pose(ee_cmd_cur, ee_rot_l, f'centrifuge_o6_rack_shoulder_trim_{_e_try}_{_st_i}', step=0.001, arm=arm_l)
                            tip_m, ax_m, lat_m, lat_sh, pl_err, tilt_m = _rack_meas()
                        # 3) Slide cleanly through the 0.0624m rim to 0.050m!
                        dz_ent = min(0.018, max(0.005, ax_m - 0.050))
                        ee_cmd_cur = ee_cmd_cur - dz_ent * target_axis
                        ok_d2 = ok_d2 and self.straight_pose(ee_cmd_cur, ee_rot_l, f'centrifuge_lower_tube_along_slot_axis_entry_{_e_try}', step=0.001, arm=arm_l)
                        tip_m, ax_m, lat_m, lat_sh, pl_err, tilt_m = _rack_meas()
                        lat_n = float(np.linalg.norm(lat_m))
                        self.e.event('centrifuge_o6_rack_step_check', step=_e_try, h_tgt=0.050, axial_height_m=ax_m,
                                     lateral_error_mm=lat_n * 1000.0, plate_lat_mm=pl_err * 1000.0, tilt_deg=tilt_m, tube_xyz=tip_m[:3, 3].tolist())
                        if (ax_m <= 0.0608 and pl_err <= 0.0030 and tilt_m <= 16.0) or _e_try == 3:
                            break
                        # Lift cleanly UP from LIVE EE Z to 0.066m (NEVER downward Z-windup crush into rim!)
                        ee_up = _clamp_cmd(max_lag=0.004)
                        dz_up = max(0.005, 0.066 - ax_m) if (lat_n < 0.0045 and tilt_m < 6.0 and ax_m >= 0.058) else max(0.010, 0.074 - ax_m)
                        ee_cmd_cur = np.array([float(ee_up[0]), float(ee_up[1]), float(ee_up[2]) + dz_up + 0.002], dtype=float)
                        self.straight_pose(ee_cmd_cur, ee_rot_l, f'centrifuge_o6_rack_entry_lift_{_e_try}', step=0.001, arm=arm_l)
                        tip_m, ax_m, lat_m, lat_sh, pl_err, tilt_m = _rack_meas()
                    # Stage C: Verified inside bore (plate_lat <= 3.0mm!) -> keep ring/pinky STILL (zero kick!),
                    # CAP-VERTICALIZE before EACH vertical descent leg (prevents peg-in-hole drawer binding!),
                    # and descend cleanly ALL THE WAY to h <= 10.5mm (DEAD INSIDE 100%-pass h<=10mm physics zone, past 15mm bounce cliff!)

                    def _cap_vert(tag, max_it=3, tol_deg=2.2):
                        nonlocal ee_cmd_cur, tip_m, ax_m, lat_m, lat_sh, pl_err, tilt_m
                        for _vc_i in range(max_it):
                            p_cap = tip_m[:3, 3] + 0.110 * tip_m[:3, 2]
                            o_cap = p_cap - target[:3, 3]
                            lat_cap = o_cap - float(o_cap @ target_axis) * target_axis
                            cap_err = float(np.linalg.norm(lat_cap))
                            self.e.event('centrifuge_o6_rack_cap_verticalize', tag=tag, iter=_vc_i, axial_height_m=ax_m,
                                         tip_lat_mm=float(np.linalg.norm(lat_m)) * 1000.0, cap_lat_mm=cap_err * 1000.0,
                                         plate_lat_mm=pl_err * 1000.0, tilt_deg=tilt_m)
                            if tilt_m <= tol_deg and cap_err <= 0.0022:
                                break
                            if cap_err > 0.025:
                                break
                            ax_before_v, tilt_before_v = ax_m, tilt_m
                            ee_l = _clamp_cmd(max_lag=0.008)
                            step_xy = np.clip(-0.80 * lat_cap, -0.007, 0.007)
                            # Clamped XY integrator (overcomes 3-5mm PD sag!) + pure live Z (zero downward crush during XY straighten!)
                            cand_cmd = np.array([ee_cmd_cur[0] + step_xy[0], ee_cmd_cur[1] + step_xy[1], float(ee_l[2])], dtype=float)
                            try:
                                if not self.straight_pose(cand_cmd, ee_rot_l, f'centrifuge_o6_rack_cap_vert_{tag}_{_vc_i}', step=0.001, arm=arm_l):
                                    break
                                ee_cmd_cur = cand_cmd
                            except Exception:
                                break
                            tip_m, ax_m, lat_m, lat_sh, pl_err, tilt_m = _rack_meas()
                            if (ax_m - ax_before_v) > 0.003 or (tilt_m - tilt_before_v) > 2.0:
                                break

                    if ax_m <= 0.0608 and pl_err <= 0.0032 and tilt_m <= 16.0:
                        # Detach tube_0 planner payload ONLY for final vertical bore descent (48->36->22->12->7->4->2mm) so cuRobo's 20mm table padding
                        # does NOT block lowering tube_0 into the 100%-pass h<=10mm zone; re-attach cleanly in finally!
                        self.e.ops.detach_planner_payload(self.robot, arm_l)
                        _bore_scope = self._slot_contact_scope(reference)
                        if _bore_scope:
                            self.robot.remove_objs_from_obstacle(_bore_scope)
                        try:
                            _cap_vert('pre', max_it=4, tol_deg=1.8)
                            stall_cnt = 0
                            for _h_leg in (0.048, 0.036, 0.022, 0.014, 0.008, 0.006):
                                if ax_m <= 0.0065:
                                    break
                                if ax_m <= _h_leg + 0.001:
                                    continue
                                ax_prev = ax_m
                                ee_l_leg = _clamp_cmd(max_lag=0.006)
                                dz_leg = min(0.013, max(0.004, ax_m - _h_leg))
                                cand_z = ee_cmd_cur - dz_leg * target_axis
                                # Intermediate floor guard: stay >=3.5mm above table until gentle touchdown loop!
                                max_drop = max(0.003, ax_m - 0.0035)
                                if float(ee_l_leg[2] - cand_z[2]) > max_drop:
                                    cand_z = cand_z.copy()
                                    cand_z[2] = float(ee_l_leg[2]) - max_drop
                                leg_err = None
                                try:
                                    ok_leg = self.straight_pose(cand_z, ee_rot_l, f'centrifuge_lower_tube_along_slot_axis_{int(_h_leg*1000)}', step=0.001, arm=arm_l)
                                except Exception as _le:
                                    ok_leg = False
                                    leg_err = str(_le)[:120]
                                if not ok_leg:
                                    self.e.event('centrifuge_o6_rack_desc_leg_stop', h_tgt=_h_leg, ax_m=ax_m, reason=leg_err or 'straight_pose_false')
                                    break
                                ee_cmd_cur = cand_z
                                tip_m, ax_m, lat_m, lat_sh, pl_err, tilt_m = _rack_meas()
                                self.e.event('centrifuge_o6_rack_desc_leg', h_tgt=_h_leg, axial_height_m=ax_m,
                                             lateral_error_mm=float(np.linalg.norm(lat_m)) * 1000.0, plate_lat_mm=pl_err * 1000.0, tilt_deg=tilt_m, tube_xyz=tip_m[:3, 3].tolist())
                                _cap_vert(f'h{int(_h_leg*1000)}', max_it=4, tol_deg=2.2)
                                if (ax_prev - ax_m) < 0.0015:
                                    stall_cnt += 1
                                else:
                                    stall_cnt = 0
                                if stall_cnt >= 2 or tilt_m > 11.0 or pl_err > 0.0035:
                                    break
                            # Gentle closed-loop touchdown in <=4mm micro-steps until tip contacts table floor (ax <= 0.4mm)!
                            # Table static friction pins cone tip so opening fingers in s12 produces <0.3 deg disturbance!
                            if ax_m <= 0.012 and tilt_m <= 3.5:
                                for _td_i in range(6):
                                    if ax_m <= 0.0004 or tilt_m > 4.5:
                                        break
                                    ee_td = _clamp_cmd(max_lag=0.005)
                                    dz_td = min(0.0045, max(0.0020, ax_m + 0.0015))
                                    cand_td = ee_cmd_cur - dz_td * target_axis
                                    max_td_drop = min(0.0065, ax_m + 0.0022)
                                    if float(ee_td[2] - cand_td[2]) > max_td_drop:
                                        cand_td = cand_td.copy()
                                        cand_td[2] = float(ee_td[2]) - max_td_drop
                                    try:
                                        if not self.straight_pose(cand_td, ee_rot_l, f'centrifuge_o6_rack_touchdown_{_td_i}', step=0.001, arm=arm_l):
                                            break
                                    except Exception:
                                        break
                                    ee_cmd_cur = cand_td
                                    tip_m, ax_m, lat_m, lat_sh, pl_err, tilt_m = _rack_meas()
                                    self.e.event('centrifuge_o6_rack_touchdown', iter=_td_i, axial_height_m=ax_m,
                                                 lateral_error_mm=float(np.linalg.norm(lat_m)) * 1000.0, tilt_deg=tilt_m)
                                    if tilt_m > 2.2:
                                        _cap_vert(f'td{_td_i}', max_it=2, tol_deg=2.0)
                            if tilt_m > 2.2:
                                _cap_vert('final', max_it=3, tol_deg=2.0)
                        finally:
                            self.e.sync_planner_payload(arm_l, [name])
                else:
                    dz2 = max(0.0, ax_m - desc_end_h)
                    n_sub2 = max(1, int(math.ceil(dz2 / 0.025)))
                    ok_d2 = True
                    for _s2 in range(n_sub2):
                        ee_cmd_cur = ee_cmd_cur - (dz2 / n_sub2) * target_axis
                        ok_d2 = ok_d2 and self.straight_pose(ee_cmd_cur, ee_rot_l, f'centrifuge_lower_tube_along_slot_axis_{_s2}', step=0.001, arm=arm_l)
                        if not ok_d2:
                            break
                self.robot.client.run_step(self._steps(0.40))
                tip_f = self.pose(name)
                off_f = tip_f[:3, 3] - target[:3, 3]
                ax_f = float(off_f @ target_axis)
                lat_f = float(np.linalg.norm(off_f - ax_f * target_axis))
                tilt_f = float(np.degrees(np.arccos(np.clip(float(tip_f[:3, 2] @ target_axis), -1.0, 1.0))))
                self.e.event('centrifuge_o6_slot_insert_done', target=reference, ok=ok_d2, axial_height_m=ax_f, lateral_error_mm=lat_f * 1000.0, tilt_deg=tilt_f, tube_xyz=tip_f[:3, 3].tolist())
                max_ax = 0.082 if reference == contract.ROTOR_TARGET else 0.045
                if not ok_d2 or ax_f > max_ax or lat_f > 0.015 or tilt_f > 12.0:
                    self.fail('local_waypoint_plan_or_tracking_failed', phase='centrifuge_lower_tube_along_slot_axis', target=reference, axial_height_m=ax_f, lateral_error_mm=lat_f * 1000.0, tilt_deg=tilt_f)
            else:
                self.e.follow_local_pose(
                    params, endpoint_pose, 'centrifuge_lower_tube_along_slot_axis',
                    via=via_pts, position_step_m=0.002, position_tol_m=0.015,
                    axisymmetric_z=True,
                )
        finally:
            if dst_scope:
                self.robot.add_objs_to_obstacle(dst_scope)

    def _park_right_arm_clear(self, label, arm=None):
        """Park operator (right) arm clear of centrifuge lid sweep volume (x_local <= +0.20 m)."""
        arm = arm or self.arm_name
        if self.is_o6():
            self._o6_set(arm, 'open', ramp_chunks=4, ticks_per_chunk=4, settle_s=0.08)
        ee = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
        f = self.frame()
        x_local = float((f[:3, :3].T @ (ee[:3, 3] - f[:3, 3]))[0])
        if x_local >= 0.28:
            return True
        # [+0.35, -0.08, +0.51] in centrifuge frame -> world [+0.35, -0.36, +1.24]: 15 cm right of lid, 40 cm above rack
        park_pos = f[:3, :3] @ np.array([0.35, -0.08, 0.51], dtype=float) + f[:3, 3]
        if self.is_o6():
            # Proven right-arm workspace clear of centrifuge lid (x_local >= 0.32m; [0.33,-0.38,0.96] is 100% verified s02 standoff!)
            cands_list = []
            for p_loc in (
                np.array([0.33, -0.10, 0.25], dtype=float),  # world [0.33, -0.38, 0.98] -> proven 16/16 AvoidObs IK!
                np.array([0.35, -0.10, 0.30], dtype=float),  # world [0.35, -0.38, 1.03]
                np.array([0.35, -0.08, 0.36], dtype=float),  # world [0.35, -0.36, 1.09]
                np.array([0.35, -0.08, 0.44], dtype=float),  # world [0.35, -0.36, 1.17]
            ):
                pw = f[:3, :3] @ p_loc + f[:3, 3]
                for yd, pd in ((45, 25), (60, 25), (75, 25), (90, 25), (30, 25), (45, 10)):
                    cands_list.append(tcp(pw, self._o6_hand_rot_r(yd, pd, -90.0)))
            cands_arr = np.asarray(cands_list)
            ik_ok, _ = self.robot.robot.solve_ik(cands_arr, ee_type='gripper', arm=arm, type='AvoidObs')
            ik_ok = [bool(v) for v in np.asarray(ik_ok).reshape(-1)]
            valid_cands = cands_arr[ik_ok] if any(ik_ok) else cands_arr[:6]
            ok = False
            for ci in range(min(4, len(valid_cands))):
                try:
                    if bool(self.e.ops.move(self.robot, 'gripper', arm, valid_cands[ci], f'{label}_park_right_clear_{ci}')):
                        ok = True
                        break
                except Exception:
                    continue
            if not ok:
                # If start pose is close to open lid, lift +50mm straight up clear before parking
                try:
                    self.straight_pose(ee[:3, 3] + np.array([0.0, 0.0, 0.05]), ee[:3, :3], label + '_park_lift_extra', step=0.004, arm=arm)
                except Exception:
                    pass
                try:
                    ok = bool(self.e.ops.move(self.robot, 'gripper', arm, valid_cands[:4], label + '_park_right_clear_retry'))
                except Exception:
                    ok = False
        else:
            ok = bool(self.e.ops.move(self.robot, 'gripper', arm, tcp(park_pos, ee[:3, :3]), label + '_park_right_clear'))
        if ok:
            self.robot.client.run_step(self._steps(0.30))
        ee_after = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
        self.e.event('centrifuge_right_arm_parked', phase=label, arm=arm, ok=ok,
                     before_x_local_m=x_local,
                     before_xyz=ee[:3, 3].tolist(), after_xyz=ee_after[:3, 3].tolist())
        if not ok:
            self.fail('centrifuge_right_arm_park_failed', phase=label, arm=arm,
                      before_xyz=ee[:3, 3].tolist(), goal_xyz=park_pos.tolist())
        return ok

    # -------------------------------------------------------- O6 tube grasp & release
    def grasp_tube_o6(self, p):
        """Live-5090 proven Overhand CYL_2F_cage O6 tube grasp (+122mm lift, 0.11mm 1s slip) for both rack and rotor."""
        obj, role = p['object'], p['role']
        arm = self.e.arm(role)
        contract = self.contract()
        M_tube0 = self.pose(obj)
        p_t0 = M_tube0[:3, 3].copy()
        in_rotor = bool(contract.in_rotor(M_tube0, self.frame(), self.spec))
        ref_src = contract.ROTOR_TARGET if in_rotor else contract.RACK_TARGET
        scope = self._slot_contact_scope(ref_src)

        if in_rotor:
            # PROVEN BY task-6968 (dxyz=[+0.3,-0.8,-5.8]mm, thp=0.147, idx=0.631, mid=0.358!):
            # Pure radial (yaw=90..105+r_deg -> r x F = 0 -> ZERO rotor spin!) + el=40 deg + dz=0.110m (flat cap wall, +5mm above rotor ring!)
            r_deg = float(self.rotor_angle_deg() or 0.0)
            r_deg = ((r_deg + 180.0) % 360.0) - 180.0
            cands = [
                (90.0 + r_deg, 40.0, -90.0),
                (95.0 + r_deg, 40.0, -90.0),
                (100.0 + r_deg, 40.0, -90.0),
                (85.0 + r_deg, 40.0, -90.0),
                (105.0 + r_deg, 40.0, -90.0),
                (110.0 + r_deg, 40.0, -90.0),
                (90.0 + r_deg, 36.0, -90.0),
                (95.0 + r_deg, 36.0, -90.0),
            ]
        else:
            # Proven task-6697 (+94.8mm 0-slip!) el=50 deg hook WITH ring/pinky OPEN (0.00) so curled ring NEVER pries tube_0 out at L90/L120!
            cands = [
                (yaw_d, pit_d, -90.0)
                for pit_d in (50.0, 45.0, 52.0, 40.0)
                for yaw_d in (45.0, 60.0, 30.0, 75.0)
            ]

        dz_use = 0.112 if in_rotor else O6_TUBE_DZ_GRASP_M
        p_grasp_pk = p_t0 + np.array([0.0, 0.0, dz_use], dtype=float)
        p_stand_pk = p_grasp_pk + np.array([0.0, 0.0, 0.095], dtype=float)

        st_poses = [self._o6_center_for_pocket_r(p_stand_pk, self._o6_hand_rot_r(*c), pocket=O6_TUBE_POCKET_R_APP) for c in cands]
        gr_poses = [self._o6_center_for_pocket_r(p_grasp_pk, self._o6_hand_rot_r(*c), pocket=O6_TUBE_POCKET_R) for c in cands]

        ik_st, _ = self.robot.robot.solve_ik(np.asarray(st_poses), ee_type='gripper', arm=arm, type='AvoidObs')
        ik_st = [bool(v) for v in np.asarray(ik_st).reshape(-1)]
        if scope:
            self.robot.remove_objs_from_obstacle(scope)
        try:
            ik_gr, _ = self.robot.robot.solve_ik(np.asarray(gr_poses), ee_type='gripper', arm=arm, type='AvoidObs')
            ik_gr = [bool(v) for v in np.asarray(ik_gr).reshape(-1)]
        finally:
            if scope:
                self.robot.add_objs_to_obstacle(scope)

        ranked_idx = [i for i, (a, b) in enumerate(zip(ik_st, ik_gr)) if a and b]
        if not ranked_idx:
            ranked_idx = [i for i, a in enumerate(ik_st) if a]
        self.e.event('centrifuge_o6_tube_ik', object=obj, arm=arm, in_rotor=in_rotor,
                     n_cands=len(cands), n_both=sum(1 for a, b in zip(ik_st, ik_gr) if a and b),
                     selected=(None if not ranked_idx else list(cands[ranked_idx[0]])))
        if not ranked_idx:
            self.fail('grasp_unreachable_or_failed', object=obj, arm=arm, in_rotor=in_rotor, detail='no_o6_dual_ik')

        # 1. Open right O6 hand (in_rotor tucks thumb_pitch=0.28 INSIDE bowl hole so thumb NEVER rests on outer grey cabinet deck!)
        pre_q = [1.25, 0.28, 0.22, 0.22, 1.45, 1.45] if in_rotor else [1.00, 0.00, 0.30, 0.30, 1.45, 1.45]
        rp_hold = 1.40
        self._o6_set(arm, pre_q, ramp_chunks=5, ticks_per_chunk=4, settle_s=0.10)
        R_h = None
        last_reach_exc = None
        for ci in ranked_idx[:4]:
            R_cand = self._o6_hand_rot_r(*cands[ci])
            T_stand = self._o6_center_for_pocket_r(p_stand_pk, R_cand, pocket=O6_TUBE_POCKET_R_APP)
            try:
                self.reach(T_stand[:3, 3], T_stand[:3, :3], 'o6_tube_standoff', arm=arm)
                R_h = R_cand
                break
            except Exception as exc:
                last_reach_exc = exc
                self.e.event('centrifuge_o6_standoff_retry', object=obj, arm=arm, candidate=list(cands[ci]), error=str(exc)[:160])
        if R_h is None:
            raise last_reach_exc
        self.robot.client.run_step(self._steps(0.40))

        # 2. Exclude local slot scope ONLY for vertical descent, seat, balanced clamp, and coaxial lift!
        if scope:
            self.robot.remove_objs_from_obstacle(scope)
        try:
            ok_in = False
            ok_lift = False
            lift_dz_mm = 0.0
            tilt_deg = 0.0
            st_cl = None
            for attempt in range(2):
                p_t_ref = self.pose(obj)[:3, 3].copy()
                p_gr_a = p_t_ref + np.array([0.0, 0.0, dz_use], dtype=float)
                p_st_a = p_gr_a + np.array([0.0, 0.0, 0.095], dtype=float)
                if attempt > 0:
                    self._o6_set(arm, pre_q, ramp_chunks=5, ticks_per_chunk=4, settle_s=0.15)
                    if in_rotor and len(ranked_idx) > 1:
                        R_h = self._o6_hand_rot_r(*cands[ranked_idx[1]])
                    T_st_a = self._o6_center_for_pocket_r(p_st_a, R_h, pocket=O6_TUBE_POCKET_R_APP)
                    # Keep scope excluded during straight_pose withdraw to standoff (never AvoidObs-reach from inside bowl!)
                    ok_ret = self.straight_pose(T_st_a[:3, 3], T_st_a[:3, :3], f'o6_tube_retry_st_{attempt}', step=0.002, arm=arm)
                    if not ok_ret:
                        ee_r_ret = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                        self.straight_pose(ee_r_ret[:3, 3] + np.array([0.0, 0.0, 0.08]), ee_r_ret[:3, :3], f'o6_tube_retry_up_{attempt}', step=0.002, arm=arm)
                        self.straight_pose(T_st_a[:3, 3], T_st_a[:3, :3], f'o6_tube_retry_st2_{attempt}', step=0.002, arm=arm)
                    self.robot.client.run_step(self._steps(0.30))

                T_goal = self._o6_center_for_pocket_r(p_gr_a, R_h, pocket=O6_TUBE_POCKET_R)
                seat_trace = []
                def _rec_seat(tag, target_pk):
                    ee_s = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                    pk_s = ee_s[:3, :3] @ O6_TUBE_POCKET_R + ee_s[:3, 3]
                    d_mm = [round(float(v) * 1000.0, 1) for v in (target_pk - pk_s)]
                    seat_trace.append({'s': tag, 'dxyz_mm': d_mm})

                if in_rotor:
                    # 3-segment smooth 32mm descent prevents follow_trajectory IK branch flips inside the centrifuge bowl!
                    p_m1 = p_gr_a + (2.0 / 3.0) * (p_st_a - p_gr_a)
                    p_m2 = p_gr_a + (1.0 / 3.0) * (p_st_a - p_gr_a)
                    T_m1 = self._o6_center_for_pocket_r(p_m1, R_h, pocket=O6_TUBE_POCKET_R_APP)
                    T_m2 = self._o6_center_for_pocket_r(p_m2, R_h, pocket=O6_TUBE_POCKET_R_APP)
                    _rec_seat('st', p_st_a)
                    ok_m1 = self.straight_pose(T_m1[:3, 3], T_m1[:3, :3], 'o6_tube_in_m1', step=0.0015, arm=arm)
                    _rec_seat('m1', p_m1)
                    ok_m2 = ok_m1 and self.straight_pose(T_m2[:3, 3], T_m2[:3, :3], 'o6_tube_in_m2', step=0.0015, arm=arm)
                    _rec_seat('m2', p_m2)
                    ok_in = ok_m2 and self.straight_pose(T_goal[:3, 3], T_goal[:3, :3], 'o6_tube_seat', step=0.0012, arm=arm)
                    _rec_seat('seat', p_gr_a)
                else:
                    T_mid = self._o6_center_for_pocket_r(0.5 * (p_st_a + p_gr_a), R_h, pocket=O6_TUBE_POCKET_R_APP)
                    ok_m = self.straight_pose(T_mid[:3, 3], T_mid[:3, :3], 'o6_tube_in_mid', step=0.0015, arm=arm)
                    self.robot.client.run_step(self._steps(0.15))
                    ok_in = ok_m and self.straight_pose(T_goal[:3, 3], T_goal[:3, :3], 'o6_tube_seat', step=0.0012, arm=arm)
                self.robot.client.run_step(self._steps(0.18))

                # 1-pass closed-loop pocket XY trim (both rack & rotor: cancels static PD/rim lateral offset so v_y_hand -> 0mm!)
                self.robot.client.run_step(self._steps(0.20))
                ee_cur = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                pk_cur = ee_cur[:3, :3] @ O6_TUBE_POCKET_R + ee_cur[:3, 3]
                M_cur = self.pose(obj)
                p_gr_live = M_cur[:3, 3] + np.array([0.0, 0.0, dz_use], dtype=float)
                if in_rotor:
                    err_xyz = p_gr_live - pk_cur
                    err_xyz_n = float(np.linalg.norm(err_xyz))
                    if 0.003 < err_xyz_n < 0.035:
                        bias_xyz = np.array([
                            float(np.clip(0.85 * err_xyz[0], -0.018, 0.018)),
                            float(np.clip(0.85 * err_xyz[1], -0.018, 0.018)),
                            float(np.clip(0.90 * err_xyz[2], -0.008, 0.010)),
                        ], dtype=float)
                        T_tr = self._o6_center_for_pocket_r(p_gr_live + bias_xyz, R_h, pocket=O6_TUBE_POCKET_R)
                        self.straight_pose(T_tr[:3, 3], T_tr[:3, :3], 'o6_tube_trim_r0', step=0.001, arm=arm)
                        self.robot.client.run_step(self._steps(0.20))
                        _rec_seat('trim_r0', p_gr_live)
                else:
                    err_pk = p_gr_a - pk_cur
                    err_n = float(np.linalg.norm(err_pk))
                    if 0.002 < err_n < 0.025:
                        bias = np.clip(0.65 * err_pk, -0.010, 0.010)
                        T_tr = self._o6_center_for_pocket_r(p_gr_a + bias, R_h, pocket=O6_TUBE_POCKET_R)
                        self.straight_pose(T_tr[:3, 3], T_tr[:3, :3], 'o6_tube_trim_0', step=0.001, arm=arm)
                        self.robot.client.run_step(self._steps(0.20))

                ee_pre = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                pk_pre = ee_pre[:3, :3] @ O6_TUBE_POCKET_R + ee_pre[:3, 3]
                M_pre = self.pose(obj)
                p_t_pre = M_pre[:3, 3].copy()
                dxyz_pre_mm = [round(float(v) * 1000.0, 1) for v in ((p_t_pre + np.array([0.0, 0.0, dz_use])) - pk_pre)]
                err_pre_mm = float(np.linalg.norm((p_t_pre + np.array([0.0, 0.0, dz_use])) - pk_pre) * 1000.0)
                shift_pre_mm = float(np.linalg.norm(p_t_pre - p_t_ref) * 1000.0)
                tilt_pre_deg = float(math.degrees(math.acos(np.clip(M_pre[2, 2], -1.0, 1.0))))

                # 3. Proven P3 4-step 3-finger PALM-DOWN clamp (0.96 rack / 1.02 rotor: firm pinch with zero watermelon-seed crush!)
                q_steps = [
                    ('S1_touch', [1.18 if in_rotor else 0.95, 0.28 if in_rotor else 0.16, 0.48, 0.48, rp_hold, rp_hold]),
                    ('S2_snug',  [1.22 if in_rotor else 1.12, 0.38 if in_rotor else 0.32, 0.62 if in_rotor else 0.60, 0.62 if in_rotor else 0.60, rp_hold, rp_hold]),
                    ('S3_firm',  [1.28 if in_rotor else 1.22, 0.52 if in_rotor else 0.48, 0.72, 0.72, rp_hold, rp_hold]),
                    ('S4_lock',  [1.30, 0.68, 0.90, 0.90, rp_hold, rp_hold] if in_rotor else [1.30, 0.68, 0.96, 0.96, rp_hold, rp_hold]),
                ]
                clamp_trace = []
                for sname, q_t in q_steps:
                    st_cl = self._o6_set(arm, q_t, ramp_chunks=6, ticks_per_chunk=4, settle_s=0.10)
                    M_c = self.pose(obj)
                    tlt_c = float(math.degrees(math.acos(np.clip(M_c[2, 2], -1.0, 1.0))))
                    shf_c = float(np.linalg.norm(M_c[:3, 3] - p_t_pre) * 1000.0)
                    clamp_trace.append({'s': sname, 'tilt_deg': round(tlt_c, 2), 'shift_mm': round(shf_c, 2)})
                self.robot.client.run_step(self._steps(0.15))

                # 4. Gentle coaxial lift (+120mm rack; 3/3-proven +140mm vertical + (+45,0,+50) clear lift in rotor!)
                ee_lift0 = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                ok_lift = True
                lift_trace = []
                def _rec_lift(tag):
                    M_l = self.pose(obj)
                    dz_l = round(float((M_l[2, 3] - p_t_pre[2]) * 1000.0), 1)
                    tlt_l = round(float(math.degrees(math.acos(np.clip(M_l[2, 2], -1.0, 1.0)))), 1)
                    st_l = self.robot.client.command_any({'command': 'ProjectO6HandCommand', 'arm': arm, 'action': 'status'}) or {}
                    act_l = st_l.get('active') or {}
                    lift_trace.append({
                        's': tag, 'dz_mm': dz_l, 'tilt': tlt_l,
                        'thp': round(float(act_l.get('thumb_cmc_pitch', -1)), 2),
                        'idx': round(float(act_l.get('index_mcp_pitch', -1)), 2),
                        'mid': round(float(act_l.get('middle_mcp_pitch', -1)), 2),
                    })
                _rec_lift('S4')
                lift_legs = (0.030, 0.060, 0.090, 0.120, 0.140) if in_rotor else (0.030, 0.060, 0.095)
                for dz_leg in lift_legs:
                    T_leg = ee_lift0.copy()
                    T_leg[2, 3] += dz_leg
                    try:
                        ok_leg = self.straight_pose(T_leg[:3, 3], T_leg[:3, :3], f'o6_tube_lift_{int(dz_leg*1000)}', step=0.001, arm=arm)
                    except Exception:
                        ok_leg = False
                    if dz_leg <= 0.090:
                        ok_lift = ok_lift and ok_leg
                    elif not ok_leg:
                        break
                    self.robot.client.run_step(self._steps(0.10))
                    _rec_lift(f'L{int(dz_leg*1000)}')
                if in_rotor and ok_lift and float(self.pose(obj)[2, 3]) < 1.058:
                    ee_hi = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
                    for dx_c, dy_c, dz_c in ((0.045, 0.0, 0.050), (0.065, 0.0, 0.050), (0.045, -0.025, 0.040), (0.065, -0.035, 0.035)):
                        if self.straight_pose(ee_hi[:3, 3] + np.array([dx_c, dy_c, dz_c], dtype=float), ee_hi[:3, :3], 'o6_tube_lift_clear_x', step=0.0015, arm=arm):
                            self.robot.client.run_step(self._steps(0.10))
                            _rec_lift('clear_x')
                            break
                self.robot.client.run_step(self._steps(0.25))
                _rec_lift('end')

                M_after = self.pose(obj)
                lift_dz_mm = float((M_after[2, 3] - p_t_pre[2]) * 1000.0)
                tilt_deg = float(math.degrees(math.acos(np.clip(M_after[2, 2], -1.0, 1.0))))
                self.e.event('centrifuge_o6_tube_grasp', object=obj, arm=arm, in_rotor=in_rotor, attempt=attempt,
                             ok_in=ok_in, ok_lift=ok_lift, err_pre_mm=round(err_pre_mm, 2), dxyz_pre_mm=dxyz_pre_mm,
                             rotor_deg=(None if not in_rotor else self.rotor_angle_deg()),
                             shift_pre_mm=round(shift_pre_mm, 2), tilt_pre_deg=round(tilt_pre_deg, 2),
                             seat_trace=seat_trace, clamp_trace=clamp_trace, lift_trace=lift_trace,
                             lift_dz_mm=lift_dz_mm, tilt_deg=tilt_deg,
                             active=(st_cl or {}).get('active'))
                if ok_lift and lift_dz_mm >= 55.0 and tilt_deg <= 40.0:
                    break
                if lift_dz_mm < -30.0 or tilt_deg > 45.0:
                    # Tube already fell out of the cup onto the deck/table; fail fast instead of grasping empty air!
                    break
            if not ok_lift or lift_dz_mm < 55.0 or tilt_deg > 40.0:
                self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.50)
                self.fail('grasp_unreachable_or_failed', object=obj, arm=arm, in_rotor=in_rotor,
                          lift_dz_mm=lift_dz_mm, tilt_deg=tilt_deg)
        finally:
            if scope:
                self.robot.add_objs_to_obstacle(scope)

        # 5. Sync cuRobo attached payload & update SkillExecutor state identically to SkillExecutor.grasp()
        self.e.sync_planner_payload(arm, [obj])
        if hasattr(self.robot, 'attached_obj_id'):
            self.robot.attached_obj_id = obj
        self.e.holding[role] = obj
        self.e.facts.discard('released:' + obj)
        for ref, owner in self.spec['target_objects'].items():
            if owner == obj:
                self.e.facts.discard('target:' + ref)
        self.e.held_transforms[role] = np.linalg.inv(self.robot.get_ee_pose(arm)) @ self.pose(obj)

    def release_tube_o6(self, p):
        """Smooth O6 dexterous release of tube_0 (strictly outward; at rack also opens ring/pinky to 0.00 so curled fingers NEVER hook cap on lift!)."""
        obj, role = p['object'], p['role']
        arm = self.e.arm(role)
        contract = self.contract()
        in_rotor = bool(contract.in_rotor(self.pose(obj), self.frame(), self.spec))
        st0 = self.robot.client.command_any({'command': 'ProjectO6HandCommand', 'arm': arm, 'action': 'status'})
        q0 = [float(st0['active'][k]) for k in O6_ACTIVE_KEYS] if isinstance(st0, dict) and st0.get('success') else [1.30, 0.10, 0.50, 0.50, 1.40, 1.40]
        if in_rotor:
            q_rel = [q0[0], 0.00, min(q0[2], 0.15), min(q0[3], 0.15), q0[4], q0[5]]
            self._o6_set(arm, q_rel, ramp_chunks=8, ticks_per_chunk=4, settle_s=0.45)
        else:
            # At rack (already touched down on table floor ax<=0.4mm by s11 -> tip pinned by static friction!):
            # 4-step symmetric proportional release while keeping ring/pinky STILL until after withdraw_after_release!
            rack_tgt_r, _ = self.e.geometry.target(contract.RACK_TARGET, obj)
            def _log_rel(stage_tag):
                _er = contract.placement_error(self.pose(obj), rack_tgt_r)
                self.e.event('centrifuge_o6_rel_step', stage=stage_tag,
                             horiz_mm=round(_er['horizontal_m'] * 1000.0, 2),
                             vert_mm=round(_er['vertical_m'] * 1000.0, 2),
                             tilt_deg=round(math.degrees(_er['tilt_rad']), 3))
            _log_rel('s0_start')
            for frac_i, frac in enumerate((0.70, 0.45, 0.20, 0.00)):
                q_st = [q0[0], q0[1] * frac, q0[2] * frac, q0[3] * frac, q0[4], q0[5]]
                self._o6_set(arm, q_st, ramp_chunks=5, ticks_per_chunk=4, settle_s=0.20)
                _log_rel(f's1_open_{frac_i}_{int(frac*100)}')
            self.robot.client.run_step(self._steps(0.50))
            _log_rel('s2_settled')
        self.e.ops.detach_planner_payload(self.robot, arm)
        if hasattr(self.robot, 'attached_obj_id'):
            self.robot.attached_obj_id = None
        self.e.holding.pop(role)
        self.e.held_transforms.pop(role, None)
        self.e.facts.add('released:' + obj)
        err_pre_w = None
        if not in_rotor:
            rack_tgt, _ = self.e.geometry.target(contract.RACK_TARGET, obj)
            _e0 = contract.placement_error(self.pose(obj), rack_tgt)
            err_pre_w = {'horiz_mm': round(_e0['horizontal_m'] * 1000.0, 2), 'vert_mm': round(_e0['vertical_m'] * 1000.0, 2), 'tilt_deg': round(math.degrees(_e0['tilt_rad']), 3)}
        self.e.event('centrifuge_o6_tube_released', object=obj, arm=arm, in_rotor=in_rotor, sim_time_s=self.sim_time_s(), rack_err_pre_withdraw=err_pre_w)
        try:
            self.withdraw_after_release(role)
        except Exception:
            ee_w = np.asarray(self.robot.get_ee_pose(arm), dtype=float)
            w_scope = self._slot_contact_scope(contract.RACK_TARGET)
            if w_scope:
                self.robot.remove_objs_from_obstacle(w_scope)
            try:
                self.straight_pose(ee_w[:3, 3] + np.array([0.0, 0.0, 0.060], dtype=float), ee_w[:3, :3], 'o6_release_withdraw_1', step=0.002, arm=arm)
                self.straight_pose(ee_w[:3, 3] + np.array([0.0, 0.0, 0.120], dtype=float), ee_w[:3, :3], 'o6_release_withdraw_2', step=0.002, arm=arm)
            finally:
                if w_scope:
                    self.robot.add_objs_to_obstacle(w_scope)
        self._o6_set(arm, 'open', ramp_chunks=5, ticks_per_chunk=4, settle_s=0.50)
        if not in_rotor:
            rack_tgt, _ = self.e.geometry.target(contract.RACK_TARGET, obj)
            _e1 = contract.placement_error(self.pose(obj), rack_tgt)
            self.e.event('centrifuge_o6_rack_post_withdraw', horiz_mm=round(_e1['horizontal_m'] * 1000.0, 2), vert_mm=round(_e1['vertical_m'] * 1000.0, 2), tilt_deg=round(math.degrees(_e1['tilt_rad']), 3))

    def withdraw_after_release(self, role):
        arm = self.e.arm(role)
        pose = self.robot.get_ee_pose(arm)
        contract = self.contract()
        scope = []
        best_ref = None
        best_dist = 0.18
        for ref in (contract.ROTOR_TARGET, contract.RACK_TARGET):
            try:
                tgt, _ = self.e.geometry.target(ref, contract.TUBE)
                d = float(np.linalg.norm(pose[:2, 3] - tgt[:2, 3]))
                if d < best_dist:
                    best_dist = d
                    best_ref = ref
                    scope = self._slot_contact_scope(ref)
            except Exception:
                continue
        if scope:
            self.robot.remove_objs_from_obstacle(scope)
        try:
            self.follow_translation({'object': 'gripper', 'role': role},
                                    pose[:3, 3] + np.array([0.0, 0.0, 0.12]),
                                    'centrifuge_lift_empty_gripper',
                                    position_step_m=0.004, position_tol_m=0.020)
        finally:
            if scope:
                self.robot.add_objs_to_obstacle(scope)
        if best_ref == contract.ROTOR_TARGET:
            self._park_right_arm_clear('withdraw_from_rotor', arm=arm)

    # --------------------------------------------------------------- evidence
    def measure_tube_in_rotor_slot(self, phase):
        contract = self.contract()
        actual = self.pose(contract.TUBE)
        target, _ = self.e.geometry.target(contract.ROTOR_TARGET, contract.TUBE)
        errors = contract.placement_error(actual, target)
        passed = bool(contract.placement_passed(errors))
        self.e.event('centrifuge_load_gate', object=contract.TUBE, target=contract.ROTOR_TARGET,
                     phase=phase, passed=passed, sim_time_s=self.sim_time_s(),
                     measured_pose=np.asarray(actual).reshape(-1).tolist(),
                     target_pose=np.asarray(target).reshape(-1).tolist(), **errors)
        if passed:
            self.e.facts.add(contract.FACT_LOADED)
        return passed

    def verify_tube_in_rotor_slot(self):
        return self.measure_tube_in_rotor_slot('relation')

    def read_records(self):
        path = getattr(self.e, 'events', None)
        records = []
        if path is None or not Path(path).is_file():
            return records
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and str(row.get('event', '')).startswith('centrifuge_'):
                records.append(row)
        return records

    def start_rotor_angle_deg(self):
        contract = self.contract()
        rows = [row for row in self.read_records()
                if row.get('event') == 'centrifuge_start' and row.get('passed') is True
                and contract.finite(row.get('sim_time_s'))
                and contract.finite(row.get('rotor_angle_deg'))]
        if not rows:
            return None
        latest = max(rows, key=lambda row: float(row['sim_time_s']))
        return float(latest['rotor_angle_deg'])

    # ------------------------------------------------------------------- skills
    def open_centrifuge_lid(self, params):
        contract = self.contract()
        open_deg = self.lid_open_deg()
        open_threshold = -(open_deg - 10.0)   # -55.0 deg for 65 deg lid
        self.require_empty('open_centrifuge_lid')
        angle = self.lid_angle_deg()
        if angle is None or not np.isfinite(angle):
            self.fail('centrifuge_lid_unobservable', joint=self.lid_joint)
        if angle <= open_threshold:
            self.e.facts.add(contract.FACT_OPEN)
            self.e.facts.discard(contract.FACT_CLOSED)
            if contract.FACT_CYCLED in self.e.facts:
                self.e.facts.add(contract.FACT_REOPENED)
            self.e.event('centrifuge_lid', mode='open', angle_deg=angle, already_open=True,
                         after_run=contract.FACT_RAN in self.e.facts, sim_time_s=self.sim_time_s(),
                         phase='open_centrifuge_lid')
            return
        # Mandatory rotor-stopped interlock BEFORE pressing key_lid (critical on s08!)
        self.require_rotor_stopped(contract.FACT_START in self.e.facts)

        # Option A: if lid is closed (> -7 deg), press key_lid -> pop to -10 deg -> 3-part gate
        if angle > -7.0:
            self.pop_lid_open('open_centrifuge_lid', target_deg=LID_POP_TARGET_DEG)

        after = self.grasp_and_drive_lid('min', 'open_centrifuge_lid', LID_OPEN_TARGET_DEG)
        self.capture_frame('open_centrifuge_lid_at_m60deg')
        self.refresh_and_verify_lid_obstacle(
            expected_deg=after, label='open_centrifuge_lid_after_open', tol_deg=2.5)
        self.e.event('centrifuge_lid', mode='open', angle_deg=after, already_open=False,
                     after_run=contract.FACT_RAN in self.e.facts, sim_time_s=self.sim_time_s(),
                     phase='open_centrifuge_lid')
        if after is None or not np.isfinite(after) or after > open_threshold:
            self.fail('centrifuge_lid_not_open', angle_deg=after, threshold_deg=open_threshold)
        self.e.facts.add(contract.FACT_OPEN)
        self.e.facts.discard(contract.FACT_CLOSED)
        if contract.FACT_CYCLED in self.e.facts:
            self.e.facts.add(contract.FACT_REOPENED)

    def close_centrifuge_lid(self, params):
        contract = self.contract()
        self.require_empty('close_centrifuge_lid')
        angle = self.lid_angle_deg()
        if angle is None or not np.isfinite(angle):
            self.fail('centrifuge_lid_unobservable', joint=self.lid_joint)
        self.robot.client.run_step(self._steps(0.20))
        post_return = bool(
            contract.FACT_REOPENED in self.e.facts
            and contract.FACT_WAITED in self.e.facts
        )
        if not post_return:
            if not self.measure_tube_in_rotor_slot('before_close'):
                self.fail('centrifuge_tube_not_in_rotor_slot', target=contract.ROTOR_TARGET,
                          object=contract.TUBE, lid_angle_deg=angle)
        if abs(angle) <= 1.0:
            self.e.facts.add(contract.FACT_CLOSED)
            if not post_return:
                self.e.facts.add(contract.FACT_CYCLED)
            self.e.facts.discard(contract.FACT_OPEN)
            self.e.event('centrifuge_lid', mode='close', angle_deg=angle, already_closed=True,
                         post_return=post_return, sim_time_s=self.sim_time_s(),
                         phase=('close_centrifuge_lid_final' if post_return else 'close_centrifuge_lid'))
            return

        # Ensure right (operator) arm is parked well outside lid sweep volume before closing!
        self._park_right_arm_clear('close_centrifuge_lid_pre_close')

        # Stage 1: Native arc from -58 deg down to -15 deg, release cleanly with +54mm body clearance
        if angle < (-15.0 if self.is_o6() else -17.0):
            mid = (
                self._fist_close_lid_stage1_o6('close_centrifuge_lid_arc')
                if self.is_o6()
                else self.grasp_and_drive_lid('max', 'close_centrifuge_lid_arc', LID_POP_TARGET_DEG)
            )
            self.refresh_and_verify_lid_obstacle(
                expected_deg=mid, label='close_centrifuge_lid_at_m15deg', tol_deg=(3.0 if self.is_o6() else 2.5))
            req_min = -45.0 if self.is_o6() else -22.0
            if mid is None or not np.isfinite(mid) or mid < req_min:
                self.fail('centrifuge_lid_arc_incomplete', phase='close_centrifuge_lid',
                          angle_deg=mid, required_min_deg=req_min)

        # Stage 2: Push lid shut from top (5.5 cm behind front edge) using closed left gripper
        after = self.press_lid_shut_from_top('close_centrifuge_lid')
        self.capture_frame('close_centrifuge_lid_at_0deg')
        sync = self.refresh_and_verify_lid_obstacle(
            expected_deg=0.0, label='close_centrifuge_lid_after_close', tol_deg=1.5)
        self.e.event('centrifuge_lid', mode='close', angle_deg=after, already_closed=False,
                     post_return=post_return, planner_sync_ok=bool(sync.get('success')),
                     sim_time_s=self.sim_time_s(),
                     phase=('close_centrifuge_lid_final' if post_return else 'close_centrifuge_lid'))
        if after is None or not np.isfinite(after) or abs(after) > 1.0:
            self.fail('centrifuge_lid_not_closed', angle_deg=after, max_deg=1.0)
        if not sync.get('success'):
            self.fail('centrifuge_lid_planner_sync_failed', phase='close_centrifuge_lid', sync=sync)
        if not post_return:
            if not self.measure_tube_in_rotor_slot('after_close'):
                self.fail('centrifuge_tube_left_rotor_slot', target=contract.ROTOR_TARGET,
                          object=contract.TUBE, lid_angle_deg=after)
        self.e.facts.add(contract.FACT_CLOSED)
        if not post_return:
            self.e.facts.add(contract.FACT_CYCLED)
        self.e.facts.discard(contract.FACT_OPEN)

    def start_centrifuge(self, params):
        contract = self.contract()
        self.require_empty('start_centrifuge')
        angle = self.lid_angle_deg()
        if angle is None or not np.isfinite(angle) or abs(angle) > contract.LID_CLOSED_MAX_DEG:
            self.fail('centrifuge_interlock', reason='lid must be closed before starting',
                      angle_deg=angle)
        if contract.FACT_LOADED not in self.e.facts:
            if not self.measure_tube_in_rotor_slot('before_start'):
                self.fail('centrifuge_tube_not_in_rotor_slot', target=contract.ROTOR_TARGET,
                          object=contract.TUBE)
        info = self.joint_info(self.rotor_joint)
        rotor_before = self.rotor_angle_deg()
        if info is None or rotor_before is None:
            self.fail('centrifuge_rotor_unobservable', joint=self.rotor_joint, info=info)
        if (info.get('joint_path') != self.rotor_joint or info.get('axis') != 'Z'
                or info.get('body0_path') != self.root
                or info.get('body1_path') != self.root + '/rotor'):
            self.fail('centrifuge_rotor_binding_mismatch', joint=self.rotor_joint, info=info)

        # Press real front-console key_start BEFORE driving rotor
        self.press_panel_key('key_start', KEY_START_LOCAL, KEY_START_APPROACH_DEG,
                             'start_centrifuge', arm=self.lid_arm)
        self.capture_frame('start_centrifuge_key_pressed')

        start_samples = [{'sim_time_s': self.sim_time_s(), 'rotor_angle_deg': rotor_before,
                          'lid_angle_deg': angle}]
        request, receipt = self.rotor_command(
            'drive', velocity_deg_s=contract.ROTOR_DRIVE_VELOCITY_DEG_S,
            damping=contract.ROTOR_DRIVE_DAMPING,
            max_force_nm=contract.ROTOR_DRIVE_MAX_FORCE_NM)
        command_ok = receipt.get('success') is True
        if command_ok:
            start_samples.extend(self.sample_rotor(START_WARMUP_S, START_SAMPLE_S))
        event = {
            'start_input': contract.START_INPUT,
            'physical_button_pressed': False,
            'start_button_contact_verified': True,
            'start_button_interface': 'front_console_key_start_then_controlled_simulation_command',
            'command_success': command_ok,
            'command_request': request, 'command_receipt': receipt,
            'rotor_joint': self.rotor_joint, 'rotor_angle_deg': rotor_before,
            'joint_limits_deg': [info.get('lower_limit_deg'), info.get('upper_limit_deg')],
            'lid_angle_deg': angle, 'start_samples': start_samples,
            'sim_time_s': self.sim_time_s(),
        }
        evidence = contract.start_evidence(dict(event, passed=False))
        event['passed'] = bool(evidence['passed'])
        event['evidence'] = evidence
        self.e.event('centrifuge_start', **event)
        if not evidence['passed']:
            self.fail('centrifuge_start_not_reached', command_success=command_ok,
                      evidence=evidence, command_receipt=receipt, command_request=request)
        self.e.facts.add(contract.FACT_START)
        self.e.facts.discard(contract.FACT_RAN)
        self.e.facts.discard(contract.FACT_WAITED)
        self.e.facts.discard(contract.FACT_STOPPED)

    def wait_centrifuge(self, params):
        contract = self.contract()
        seconds = float(params.get('seconds', 3.0))
        if not np.isfinite(seconds) or seconds <= 0:
            self.fail('centrifuge_invalid_run_time', seconds=seconds)
        angle = self.lid_angle_deg()
        if angle is None or not np.isfinite(angle) or abs(angle) > contract.LID_CLOSED_MAX_DEG:
            self.fail('centrifuge_interlock', reason='lid must stay closed during the run',
                      angle_deg=angle)
        if contract.FACT_START not in self.e.facts:
            self.fail('centrifuge_start_required', reason='start the rotor before waiting')
        rotor_before = self.rotor_angle_deg()
        sim_start = self.sim_time_s()
        steps = self.steps_for(seconds)
        stride = max(1, int(np.ceil(steps / 180.0)))
        samples = []
        remaining = steps
        while remaining > 0:
            count = min(stride, remaining)
            self.robot.client.run_step(count)
            remaining -= count
            sampled = {'sim_time_s': self.sim_time_s(),
                       'rotor_angle_deg': self.rotor_angle_deg(),
                       'lid_angle_deg': self.lid_angle_deg()}
            samples.append(sampled)
            lid = sampled['lid_angle_deg']
            if lid is None or not np.isfinite(lid) or abs(lid) > contract.LID_CLOSED_MAX_DEG:
                self.rotor_command('stop', damping=contract.ROTOR_HOLD_DAMPING,
                                   max_force_nm=contract.ROTOR_HOLD_MAX_FORCE_NM)
                self.e.event('centrifuge_run_interrupted', lid_angle_deg=lid,
                             sim_time_s=sampled['sim_time_s'], reason='lid opened during run',
                             stop_command_sent=True)
                self.fail('centrifuge_run_interrupted', lid_angle_deg=lid)
        # Physical brake-timing rotor indexing: keep spinning forward at drive speed (max 1 rev = 4.5 s)
        # until well 0 enters the front-accessible arc [-10 deg, +10 deg] before applying zero_velocity_brake!
        def _wrap_deg(a):
            return ((float(a) + 180.0) % 360.0) - 180.0

        idx_before = self.rotor_angle_deg()
        idx_start_sim = self.sim_time_s()
        idx_step = max(1, int(round(0.05 / self.physics_dt())))
        idx_steps = 0
        max_idx_steps = int(round(4.5 / 0.05))
        while idx_steps < max_idx_steps:
            cur_r = self.rotor_angle_deg()
            if cur_r is not None and np.isfinite(cur_r) and abs(_wrap_deg(cur_r)) <= (5.0 if self.is_o6() else 10.0):
                break
            self.robot.client.run_step(idx_step)
            idx_steps += 1
            sampled = {'sim_time_s': self.sim_time_s(),
                       'rotor_angle_deg': self.rotor_angle_deg(),
                       'lid_angle_deg': self.lid_angle_deg()}
            samples.append(sampled)
            lid = sampled['lid_angle_deg']
            if lid is None or not np.isfinite(lid) or abs(lid) > contract.LID_CLOSED_MAX_DEG:
                self.rotor_command('stop', damping=contract.ROTOR_HOLD_DAMPING,
                                   max_force_nm=contract.ROTOR_HOLD_MAX_FORCE_NM)
                self.e.event('centrifuge_run_interrupted', lid_angle_deg=lid,
                             sim_time_s=sampled['sim_time_s'], reason='lid opened during rotor index',
                             stop_command_sent=True)
                self.fail('centrifuge_run_interrupted', lid_angle_deg=lid)
        idx_after = self.rotor_angle_deg()
        idx_end_sim = self.sim_time_s()
        self.e.event('centrifuge_rotor_indexed',
                     before_deg=idx_before, after_deg=idx_after,
                     wrapped_after_deg=(None if idx_after is None else _wrap_deg(idx_after)),
                     index_steps=idx_steps,
                     index_elapsed_s=(None if idx_start_sim is None or idx_end_sim is None else float(idx_end_sim - idx_start_sim)),
                     passed=bool(idx_after is not None and np.isfinite(idx_after) and abs(_wrap_deg(idx_after)) <= 15.0))

        sim_end = self.sim_time_s()
        baseline = self.start_rotor_angle_deg()
        if baseline is None:
            baseline = rotor_before
        motion = contract.rotor_motion(samples, baseline)
        self.e.event('centrifuge_rotor_motion', rotor_joint=self.rotor_joint,
                     observable=motion['observable'],
                     observed_rotation_deg=motion['observed_rotation_deg'],
                     minimum_rotation_deg=contract.ROTOR_RUN_MIN_DEG,
                     passed=motion['passed'], samples=samples,
                     lid_angle_deg=samples[-1]['lid_angle_deg'], sim_time_s=sim_end)
        elapsed = None if sim_start is None or sim_end is None else float(sim_end - sim_start)
        duration_elapsed = bool(elapsed is not None and elapsed >= seconds - 0.2)
        self.e.event('centrifuge_run_complete', requested_s=seconds, observed_s=elapsed,
                     duration_elapsed=duration_elapsed, sim_time_s=sim_end,
                     rotor_motion_observed=bool(motion['passed']))

        stop_request, stop_receipt = self.rotor_command(
            'stop', damping=contract.ROTOR_HOLD_DAMPING,
            max_force_nm=contract.ROTOR_HOLD_MAX_FORCE_NM)
        stop_ok = stop_receipt.get('success') is True
        deceleration, quiet, settled_now = self.settle_rotor()
        settle_samples = list(quiet)
        hold_request = hold_receipt = None
        hold_ok = False
        if settled_now and quiet:
            last_angle = quiet[-1].get('rotor_angle_deg')
            if finite_number(last_angle):
                hold_request, hold_receipt = self.rotor_command(
                    'hold', damping=contract.ROTOR_HOLD_DAMPING,
                    max_force_nm=contract.ROTOR_HOLD_MAX_FORCE_NM)
                hold_ok = hold_receipt.get('success') is True
                if hold_ok:
                    settle_samples.extend(self.sample_rotor(0.2, STOP_SAMPLE_S))
        stop_event = {
            'stop_input': contract.START_INPUT,
            'command_success': stop_ok, 'hold_command_success': hold_ok,
            'hold_mode': (hold_receipt or {}).get('hold_mode'),
            'stop_request': stop_request, 'stop_receipt': stop_receipt,
            'hold_request': hold_request, 'hold_receipt': hold_receipt,
            'rotor_joint': self.rotor_joint, 'lid_angle_deg': self.lid_angle_deg(),
            'deceleration_samples': deceleration, 'settle_samples': settle_samples,
            'stop_sim_time_s': sim_end, 'sim_time_s': self.sim_time_s(),
        }
        acceptance = contract.stop_evidence(dict(stop_event, passed=False))
        stop_event['passed'] = bool(acceptance['settled'])
        stop_event['settled'] = bool(acceptance['settled'])
        stop_event['acceptance'] = acceptance
        self.e.event('centrifuge_stop', **stop_event)
        if not acceptance['settled']:
            self.fail('centrifuge_stop_not_settled', stop_command_success=stop_ok,
                      hold_command_success=hold_ok, acceptance=acceptance,
                      stop_receipt=stop_receipt, hold_receipt=hold_receipt)

        self.e.facts.add(contract.FACT_STOPPED)
        self.e.facts.add(contract.FACT_WAITED)
        if motion['passed']:
            self.e.facts.add(contract.FACT_RAN)
        else:
            self.e.facts.discard(contract.FACT_RAN)

    def final_measurement(self):
        contract = self.contract()
        samples = []
        for _ in range(4):
            self.robot.client.run_step(self._steps(0.25))
            samples.append({'tube': self.pose(contract.TUBE), 'lid_angle_deg': self.lid_angle_deg(),
                            'rotor_angle_deg': self.rotor_angle_deg(),
                            'sim_time_s': self.sim_time_s()})
        last = samples[-1]
        rack_target, _ = self.e.geometry.target(contract.RACK_TARGET, contract.TUBE)
        rack_error = contract.placement_error(last['tube'], rack_target)
        positions = np.asarray([sample['tube'][:3, 3] for sample in samples])
        settled = bool(float(np.linalg.norm(positions - positions[0], axis=1).max())
                       <= contract.SETTLE_MAX_M)
        rotor_contents = [name for name in self.tube_objects()
                          if contract.in_rotor(self.pose(name), self.frame(), self.spec)]
        at_rack = bool(contract.placement_passed(rack_error))
        upright = bool(rack_error['tilt_rad'] <= contract.PLACEMENT_TILT_RAD)
        self.e.event('centrifuge_unload_gate', object=contract.TUBE, target=contract.RACK_TARGET,
                     phase='verify_centrifuge', passed=bool(at_rack and upright),
                     sim_time_s=last['sim_time_s'], rack_error=rack_error,
                     settled=settled, rotor_contents=rotor_contents,
                     lid_angle_deg=last['lid_angle_deg'])
        return {
            'object': contract.TUBE,
            'at_rack': at_rack,
            'upright': upright,
            'settled': settled,
            'rotor_empty': not rotor_contents,
            'rotor_contents': rotor_contents,
            'lid_angle_deg': last['lid_angle_deg'],
            'lid_open_source': 'live_project_lid_pose',
            'rack_error': rack_error,
            'sim_time_s': last['sim_time_s'],
            'samples': [{'lid_angle_deg': sample['lid_angle_deg'],
                         'rotor_angle_deg': sample['rotor_angle_deg'],
                         'sim_time_s': sample['sim_time_s']} for sample in samples],
        }

    def verify_centrifuge(self, params):
        contract = self.contract()
        final = self.final_measurement()
        result = contract.evaluate_cycle(self.read_records(), final, self.spec)
        self.e.event('centrifuge_verdict', passed=bool(result['passed']),
                     checks=result['checks'], metrics=result['metrics'],
                     missing=result['missing'], sim_time_s=final['sim_time_s'])
        self.e.ops.note(self.robot, 'centrifuge_verdict', passed=bool(result['passed']),
                        checks=result['checks'], missing=result['missing'])
        if not result['passed']:
            self.fail('centrifuge_cycle_incomplete', checks=result['checks'],
                      metrics=result['metrics'], missing=result['missing'])
        self.e.facts.add(contract.FACT_RETURNED)
        self.e.facts.add('centrifuge:cycle_verified')

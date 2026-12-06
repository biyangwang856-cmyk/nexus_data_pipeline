"""Project-local read-only diagnostics and arm-scoped planner attachment cleanup."""
import json,math,os
from itertools import product
from pathlib import Path

_controller=None
MAX_LOCAL_ARM_JOINT_STEP_RAD = .18
# Opt-in, per-call FollowTrajectory retime used only by the isolated rack probe.
# The probe client and the Isaac server are separate processes, so the client
# arms the retime through the shared episode-evidence directory.
PROBE_RETIME_ENV = 'GENIE_PROBE_FOLLOW_STEP_RAD'
PROBE_RETIME_FLAG = 'probe-follow-retime.json'
PROBE_RETIME_MAX_FACTOR = 12.
# Opt-in, per-plan FK-exact straight-line selection used only by the isolated
# rack probe's A1 lowering. r18 proved that a native "successful" IK answer is
# only bounded by the 5 mm solver tolerance: the native filter keeps the
# continuous candidate nearest the previous joint state, so both 8 mm lowering
# segments dispatched a joint plan whose own FK was about 0.9 mm short and 1 mm
# off the fixed A1 axis. The probe writes this narrow stage marker into the
# shared episode-evidence directory around the lowering; every other task never
# sees it. It is not an env fallback: the file both arms the mode and carries
# the acceptance tolerance, and its phase must name the lowering.
PROBE_EXACT_LINE_FLAG = 'probe-exact-line.json'
PROBE_EXACT_LINE_PHASE = 'rack_probe_lower_A1_exact_line'
PROBE_EXACT_LINE_DEFAULT_POSITION_TOL_M = .0003
PROBE_EXACT_LINE_DEFAULT_ORIENTATION_TOL_RAD = .003
PROBE_EXACT_LINE_MAX_RETRIES = 32
PROBE_EXACT_LINE_WITNESS_LIMIT = 128
G2_COUPLED_WRIST_LIMIT_RAD = 1.92
G2_COUPLED_WRIST_PAIRS = (
    ('idx26_arm_l_joint6', 'idx27_arm_l_joint7'),
    ('idx66_arm_r_joint6', 'idx67_arm_r_joint7'),
)


def arm_joint_indices(names):
    return [index for index, name in enumerate(names)
            if '_arm_l_joint' in name or '_arm_r_joint' in name]

def g2_coupled_wrist_mask(names, positions):
    """Evaluate both native sum-and-difference limits on every waypoint."""
    pairs = []
    for first, second in G2_COUPLED_WRIST_PAIRS:
        if first not in names and second not in names:
            continue
        if first not in names or second not in names:
            raise ValueError('Incomplete G2 wrist pair in native plan')
        pairs.append((names.index(first), names.index(second)))
    if not pairs:
        raise ValueError('G2 wrist joints missing from native plan')
    valid = abs(positions[..., pairs[0][0]]) + abs(positions[..., pairs[0][1]]) <= G2_COUPLED_WRIST_LIMIT_RAD
    for first, second in pairs[1:]:
        valid = valid & (abs(positions[..., first]) + abs(positions[..., second]) <= G2_COUPLED_WRIST_LIMIT_RAD)
    return valid


def g2_trajectory_candidate_mask(names, positions, successes):
    within_limit = g2_coupled_wrist_mask(names, positions).all(-1)
    try:
        return successes & within_limit.reshape(successes.shape)
    except (ValueError, RuntimeError) as exc:
        raise ValueError('G2 joint-path candidate dimensions do not match the planner result') from exc


def g2_endpoint_ik_seed(names, positions, successes):
    """Select the first native-ranked endpoint seed that meets wrist limits."""
    import numpy as np

    positions, successes = np.asarray(positions), np.asarray(successes, dtype=bool)
    if positions.ndim != 3 or successes.shape != positions.shape[:2] or not successes.shape[1]:
        raise ValueError('G2 endpoint IK candidate dimensions do not match the planner result')
    eligible = successes & g2_coupled_wrist_mask(names, positions)
    return eligible.argmax(axis=1), eligible.any(axis=1)


def probe_support_ray(query, origin, support):
    """Find the table below a workpiece without changing either collider."""
    hits = []

    def collect(hit):
        collision, body = str(hit.collision), str(hit.rigid_body)
        hits.append({'distance_m': float(hit.distance), 'position': [float(v) for v in hit.position],
                     'normal': [float(v) for v in hit.normal], 'collision': collision, 'body': body,
                     'requested_support': any(path == support or path.startswith(support + '/')
                                              for path in (collision, body))})
        return True

    query.raycast_all(origin, (0., 0., -1.), .34, collect)
    hits.sort(key=lambda hit: hit['distance_m'])
    chosen = next((hit for hit in hits if hit['requested_support']), None)
    if chosen is None:
        return hits[0] if hits else None
    if hits[0] is not chosen:
        chosen['nearest_occluder'] = hits[0]
    return chosen


def swept_payload_clearance(tool_poses, payload_in_tool, payload_bounds, fixture_bounds):
    """Conservative oriented-payload clearance in the registered fixture frame."""
    import numpy as np

    transforms = np.asarray(tool_poses) @ np.asarray(payload_in_tool)
    corners = np.asarray(list(product(*zip(*payload_bounds))))
    points = corners @ transforms[:, :3, :3].transpose(0, 2, 1) + transforms[:, None, :3, 3]
    bounds = np.asarray(fixture_bounds, dtype=float)
    separation = np.maximum(bounds[0] - points.max(axis=1), points.min(axis=1) - bounds[1])
    if not np.isfinite(separation).all():
        raise ValueError('Nonfinite transport clearance witness')
    return float(separation.max(axis=1).min())


def centrifuge_relative_angle_deg(base_pose, rotor_pose):
    """Measured rotor angle about the task centrifuge's vertical joint axis."""
    import numpy as np

    relative = (np.linalg.inv(np.asarray(base_pose, dtype=float))
                @ np.asarray(rotor_pose, dtype=float))
    return float(np.degrees(np.arctan2(relative[1, 0], relative[0, 0])))


def tool_pose_matrices(positions, quaternions_wxyz):
    """Convert native FK components, including interleaved quaternion views."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    xyz = np.asarray(positions).reshape(-1, 3)
    wxyz = np.asarray(quaternions_wxyz).reshape(-1, 4)
    if len(xyz) != len(wxyz) or not len(xyz):
        raise ValueError('Mismatched native FK pose components')
    matrices = np.repeat(np.eye(4)[None], len(xyz), axis=0)
    matrices[:, :3, :3] = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
    matrices[:, :3, 3] = xyz
    return matrices


def continuous_ik_candidates(names, positions, current_positions):
    """Keep the IK solutions reachable from the previous waypoint's branch."""
    import numpy as np

    arm = arm_joint_indices(names)
    if not arm:
        raise ValueError('The G2 IK solve has no arm joints')
    solutions = np.asarray(positions)[..., arm]
    current = np.asarray(current_positions)[:, arm]
    if solutions.ndim == 3:
        current = current[:, None, :]
    steps = np.abs(solutions - current)
    return np.all(np.isfinite(steps) & (steps <= MAX_LOCAL_ARM_JOINT_STEP_RAD), axis=-1)


def solve_from_local_joint_seed(solver, solve, args, options):
    """Run the native collision-aware optimizer from the last continuous branch."""
    config = solver.config
    current = options['current_state']
    seeds = current.position.unsqueeze(1).expand(-1, config.num_seeds, -1).contiguous()
    old_lm, old_early = config.use_lm_seed, config.exit_early
    try:
        # The LM seed generator otherwise replaces even caller-provided starts.
        config.use_lm_seed = False
        config.exit_early = False
        return solve(*args, **{**options, 'seed_config': seeds})
    finally:
        config.use_lm_seed, config.exit_early = old_lm, old_early


def largest_arm_joint_step(planned_names, planned_positions, measured_names, measured_positions):
    """Measure the largest adjacent arm command, including the live start."""
    import numpy as np

    names = list(planned_names)
    indices = arm_joint_indices(names)
    if not indices:
        raise ValueError('The G2 local joint plan has no arm joints')
    start_by_name = dict(zip(measured_names, measured_positions, strict=True))
    start = [start_by_name[names[i]] for i in indices]
    positions = np.asarray(planned_positions)[:, indices]
    differences = np.abs(np.diff(np.vstack([start, positions]), axis=0))
    if not np.isfinite(differences).all():
        raise ValueError('The G2 local joint plan contains nonfinite positions')
    waypoint, joint = np.unravel_index(np.argmax(differences), differences.shape)
    return {'waypoint': int(waypoint), 'joint': names[indices[joint]],
            'step_rad': float(differences[waypoint, joint])}


def _probe_retime_value(raw):
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError('Probe retime step must be a number of radians') from exc
    if not 0. <= value <= MAX_LOCAL_ARM_JOINT_STEP_RAD:
        raise ValueError(f'Probe retime step must be within [0, {MAX_LOCAL_ARM_JOINT_STEP_RAD}] rad')
    return value


def probe_retime_step():
    """Read the per-drive-step target armed for the running rack probe.

    The probe writes its flag into the shared episode-evidence directory; the
    environment variable is accepted as the explicit container-level fallback.
    Unset (the default for every other task) returns 0, which disables retiming.
    """
    evidence = os.environ.get('GENIE_EPISODE_EVIDENCE')
    if evidence:
        flag = Path(evidence) / PROBE_RETIME_FLAG
        try:
            payload = json.loads(flag.read_text(encoding='utf-8'))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            raise ValueError(f'Unreadable {PROBE_RETIME_FLAG}') from exc
        else:
            return _probe_retime_value(payload.get('step_rad'))
    raw = os.environ.get(PROBE_RETIME_ENV, '')
    if not raw.strip():
        return 0.
    return _probe_retime_value(raw)


def probe_retime_factor(step_rad, target_rad, maximum=PROBE_RETIME_MAX_FACTOR):
    """Time-scale a native plan only until its largest drive step meets the target."""
    if target_rad <= 0. or step_rad <= target_rad:
        return 1.
    return float(min(maximum, math.ceil(step_rad / target_rad)))


def probe_retimed_plan(motion, plan, measured_names, measured_positions, target_rad,
                       maximum=PROBE_RETIME_MAX_FACTOR):
    """Retime a probe FollowTrajectory plan from the live measured joint pose.

    The native `_resample_cmd_plan` interpolates only the plan's own waypoints,
    so a live start that precedes them never joins the slowed path and its first
    command keeps the full measured->waypoint step at any factor. Prepend the
    measured pose, mapped by joint name into the plan's joint order, and retime
    that augmented path with the native resampler so the first dispatched
    command is interpolated too. The plan is retimed in place, keeping its joint
    order and endpoint; derivative fields, when the native plan carries them,
    stay in the same contract and are scaled like the native resample. The
    witness is measured on the commands that will actually be dispatched, and
    the factor is only raised until the target is met or the native cap is
    reached: the target is never relaxed.
    """
    import torch

    names = list(plan.joint_names)
    start_by_name = dict(zip(measured_names, measured_positions, strict=True))
    missing = [name for name in names if name not in start_by_name]
    if missing:
        raise ValueError(f'Measured state is missing native plan joints: {missing}')
    originals = {}
    for field in ('position', 'velocity', 'acceleration', 'jerk'):
        value = getattr(plan, field, None)
        if value is not None:
            originals[field] = value.detach().clone()
    reference = originals['position']
    start = torch.as_tensor([start_by_name[name] for name in names],
                            dtype=reference.dtype, device=reference.device).view(1, -1)

    def retime_from_start(factor):
        plan.position = torch.cat([start, originals['position']], dim=0)
        for field in ('velocity', 'acceleration', 'jerk'):
            value = originals.get(field)
            if value is not None:
                # The live start has no planned derivative; keep the field
                # present (same contract) and let the native resampler scale
                # the interpolated replacements.
                setattr(plan, field, torch.cat([value.new_zeros(value[:1].shape), value], dim=0))
        return motion._resample_cmd_plan(plan, factor)

    step = largest_arm_joint_step(names, originals['position'].detach().cpu().numpy(),
                                  measured_names, measured_positions)['step_rad']
    factor = probe_retime_factor(step, target_rad, maximum)
    while True:
        retimed = retime_from_start(factor)
        positions = retimed.position.detach().cpu().numpy()
        witness = largest_arm_joint_step(names, positions, measured_names, measured_positions)
        if witness['step_rad'] <= target_rad + 1e-6 or factor >= maximum:
            return retimed, factor, witness
        factor = min(maximum, factor + 1)


def _exact_line_tolerance(payload, key, default, maximum):
    try:
        value = float(payload.get(key, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Probe exact-line {key} must be a number') from exc
    if not 0. < value <= maximum:
        raise ValueError(f'Probe exact-line {key} must be within (0, {maximum}]')
    return value


def probe_exact_line_target():
    """Read the probe's FK-exact line request, or None for every other task.

    The marker is written by the isolated rack probe around the A1 lowering. It
    is deliberately stricter than the retime flag: the file must exist, be
    enabled, and name the lowering phase, so a stale or unrelated evidence file
    can never change another task's native planning.
    """
    evidence = os.environ.get('GENIE_EPISODE_EVIDENCE')
    if not evidence:
        return None
    flag = Path(evidence) / PROBE_EXACT_LINE_FLAG
    try:
        payload = json.loads(flag.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f'Unreadable {PROBE_EXACT_LINE_FLAG}') from exc
    if not isinstance(payload, dict) or payload.get('enabled') is not True:
        return None
    phase = payload.get('phase')
    if not isinstance(phase, str) or not phase.startswith('rack_probe_lower_A1'):
        return None
    return {
        'position_tolerance_m': _exact_line_tolerance(
            payload, 'position_tolerance_m',
            PROBE_EXACT_LINE_DEFAULT_POSITION_TOL_M, .005),
        'orientation_tolerance_rad': _exact_line_tolerance(
            payload, 'orientation_tolerance_rad',
            PROBE_EXACT_LINE_DEFAULT_ORIENTATION_TOL_RAD, .05),
        'phase': phase,
    }


def exact_line_arm_side(arm):
    """Decode the native arm argument without assuming one concrete spelling."""
    if isinstance(arm, str):
        value = arm.strip().lower()
        if value in ('right', 'r', 'true', '1'):
            return True
        if value in ('left', 'l', 'false', '0'):
            return False
    elif isinstance(arm, bool):
        return arm
    elif isinstance(arm, (int, float)):
        return bool(arm)
    return None


def exact_line_tool(motion, arm=None):
    """Active gripper tool frame, matching the native planner's tool order."""
    right = exact_line_arm_side(arm)
    if right is None:
        # The marker is armed only for this right-arm probe lowering; the native
        # motion object also tracks the active side, so a missing arm argument
        # must not silently fall back to the passive left tool.
        right = bool(getattr(motion, '_active_is_right', True))
    side = 'r' if right else 'l'
    frames = list(getattr(getattr(motion, 'planner', None), 'tool_frames', None) or ())
    preferred = f'gripper_{side}_center_link'
    match = next((frame for frame in frames if f'gripper_{side}_' in frame), None)
    return match or preferred, right


def _native_array(value):
    if value is None:
        return None
    import numpy as np

    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    if hasattr(value, 'numpy'):
        value = value.numpy()
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None


def _pose_components(value):
    """(position [N,3], quaternion wxyz [N,4]) from a native Pose or array."""
    import numpy as np

    position = _native_array(getattr(value, 'position', None))
    quaternion = _native_array(getattr(value, 'quaternion', None))
    if position is not None and quaternion is not None:
        position, quaternion = position.reshape(-1, 3), quaternion.reshape(-1, 4)
        if len(position) and len(position) == len(quaternion):
            return position, quaternion
    array = _native_array(value)
    if array is not None and array.ndim >= 1 and array.shape[-1] == 7:
        flat = array.reshape(-1, 7)
        if np.isfinite(flat).all():
            return flat[:, :3], flat[:, 3:7]
    return None, None


def goal_tool_target(goal, tool):
    """Target pose of `tool`, in the same robot-base frame as native FK.

    `follow_trajectory` calls `solve_pose` with a GoalToolPose whose tool poses
    are already expressed in the planner's base frame, so a candidate's FK from
    `planner.compute_kinematics` is directly comparable. Both a Pose-valued
    mapping and a raw Pose/7-column array are accepted; an unavailable target is
    returned as (None, None) and the caller rejects the plan instead of guessing.
    """
    get_link_pose = getattr(goal, 'get_link_pose', None)
    if callable(get_link_pose):
        if tool not in goal.tool_frames or goal.horizon != 1 or goal.num_goalset != 1:
            return None, None
        return _pose_components(get_link_pose(tool))

    containers = []
    for name in ('tool_poses', 'goal_tool_poses', 'poses', 'pose'):
        value = getattr(goal, name, None)
        if value is not None:
            containers.append(value)
    if isinstance(goal, dict):
        containers.insert(0, goal)
    for container in containers:
        chosen = None
        if isinstance(container, dict):
            if tool in container:
                chosen = container[tool]
            else:
                side = '_r_' if '_r_' in tool else '_l_' if '_l_' in tool else None
                matches = [key for key in container
                           if isinstance(key, str) and side and side in key]
                if not matches:
                    matches = [key for key in container
                               if isinstance(key, str) and '_center_link' in key]
                if len(matches) == 1:
                    chosen = container[matches[0]]
        elif isinstance(container, (list, tuple)):
            frames = list(getattr(goal, 'ordered_tool_frames', None) or ())
            if tool in frames and frames.index(tool) < len(container):
                chosen = container[frames.index(tool)]
            elif len(container) == 1:
                chosen = container[0]
        else:
            chosen = container
        if chosen is not None:
            position, quaternion = _pose_components(chosen)
            if position is not None:
                return position, quaternion
    return _pose_components(goal)


def _tile_target(values, batch, seeds):
    import numpy as np

    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[None]
    if len(array) == 1:
        return np.repeat(array, batch * seeds, axis=0)
    if len(array) == batch:
        return np.repeat(array, seeds, axis=0)
    if len(array) == batch * seeds:
        return array
    return None


def pose_errors(fk_position, fk_quaternion, target_position, target_quaternion):
    """Per-candidate position and geodesic orientation residual."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    fk_position = np.asarray(fk_position, dtype=float).reshape(-1, 3)
    position_error = np.linalg.norm(fk_position - np.asarray(target_position, dtype=float).reshape(-1, 3), axis=1)
    if target_quaternion is None:
        return position_error, np.zeros(len(position_error))
    fk_quaternion = np.asarray(fk_quaternion, dtype=float).reshape(-1, 4)
    target_quaternion = np.asarray(target_quaternion, dtype=float).reshape(-1, 4)
    actual = Rotation.from_quat(fk_quaternion[:, [1, 2, 3, 0]])
    wanted = Rotation.from_quat(target_quaternion[:, [1, 2, 3, 0]])
    return position_error, (wanted.inv() * actual).magnitude()


def tool_pose_from_joints(motion, names, positions, tool):
    """Native base-frame tool pose for a batch of joint vectors."""
    import numpy as np
    from curobo.types import JointState

    positions = np.asarray(positions, dtype=np.float32)
    if positions.ndim != 2 or not positions.size or not list(names):
        return None, None
    to_device = getattr(getattr(motion, 'tensor_args', None), 'to_device', None)
    if to_device is not None:
        tensor = to_device(positions)
    else:
        import torch
        tensor = torch.as_tensor(positions)
    joints = JointState.from_position(tensor, joint_names=list(names))
    kinematics = motion.planner.compute_kinematics(joints)
    pose = kinematics.tool_poses.get_link_pose(tool)
    position, quaternion = _pose_components(pose)
    if position is None or quaternion is None or len(position) != len(positions):
        return None, None
    return position, quaternion


def select_exact_candidates(valid, position_error, orientation_error, config, distance=None):
    """Choose the candidate whose own FK meets the requested TCP pose.

    The native 'closest previous joint state' selection never optimises the
    Cartesian residual, and the native solver only promises its 5 mm position
    tolerance. This first requires the tight position and orientation tolerance;
    among candidates that meet it, the one nearest the live joint state wins, so
    an equally exact far branch can never replace the continuous local one just
    for a micrometre of Cartesian error. It returns every row's best index even
    when a row is not complete so the rejection can log the actual residual.
    """
    import numpy as np

    valid = np.asarray(valid, dtype=bool)
    position_error = np.asarray(position_error, dtype=float)
    orientation_error = np.asarray(orientation_error, dtype=float)
    if (valid.ndim != 2 or position_error.shape != valid.shape
            or orientation_error.shape != valid.shape):
        return None, None, None
    eligible = valid & np.isfinite(position_error) & np.isfinite(orientation_error)
    accepted = (eligible
                & (position_error <= config['position_tolerance_m'] + 1e-12)
                & (orientation_error <= config['orientation_tolerance_rad'] + 1e-12))
    complete = accepted.any(axis=1)
    if distance is not None:
        distance = np.asarray(distance, dtype=float)
    if distance is None or distance.shape != accepted.shape:
        score = np.where(accepted, position_error + 1e-6 * orientation_error, np.inf)
    else:
        score = np.where(accepted, distance + 1e-6 * position_error, np.inf)
    fallback = np.where(eligible, position_error + 1e-6 * orientation_error, np.inf)
    # A complete row always selects an accepted candidate; an incomplete row
    # keeps its best eligible candidate only so the rejection can log it.
    best = np.where(complete, score.argmin(axis=1), fallback.argmin(axis=1))
    return best, complete, accepted


def exact_line_selection(motion, solver, result, goal, tool, config, fk=None, current=None):
    """FK-score the native candidates of one waypoint against its target pose."""
    import numpy as np

    # `result.solution` is laid out in the solver's joint order (the same
    # convention the project's direct IK planner uses); js_solution names are
    # only a fallback for a solver result that does not expose them.
    names = list(getattr(solver, 'joint_names', None)
                 or getattr(getattr(result, 'js_solution', None), 'joint_names', None) or [])
    positions = _native_array(getattr(result, 'solution', None))
    if positions is None:
        positions = _native_array(getattr(getattr(result, 'js_solution', None), 'position', None))
    if positions is None or not names:
        return {'failure': 'candidate_state_unavailable'}
    if positions.ndim == 4 and positions.shape[1] == 1:
        positions = positions[:, 0]
    if positions.ndim == 2:
        positions = positions[:, None, :]
    if positions.ndim != 3 or positions.shape[-1] != len(names):
        return {'failure': 'candidate_shape_unsupported'}
    batch, seeds, dof = positions.shape
    success = _native_array(getattr(result, 'success', None))
    if success is None:
        return {'failure': 'candidate_success_unavailable'}
    success = np.asarray(success, dtype=bool)
    if success.ndim == 3 and success.shape[-1] == 1:
        success = success[..., 0]
    if success.ndim == 1:
        success = success[:, None]
    if success.shape != (batch, seeds):
        try:
            success = np.broadcast_to(success.reshape(batch, -1), (batch, seeds)).copy()
        except ValueError:
            return {'failure': 'candidate_success_shape'}
    target_position, target_quaternion = goal_tool_target(goal, tool)
    if target_position is None:
        return {'failure': 'goal_target_unavailable', 'tool': tool,
                'goal_type': type(goal).__name__,
                'goal_attributes': [name for name in (
                    'tool_poses', 'goal_tool_poses', 'poses', 'pose',
                    'ordered_tool_frames', 'num_goalset') if hasattr(goal, name)]}
    target_position = _tile_target(target_position, batch, seeds)
    if target_position is None:
        return {'failure': 'goal_target_batch_mismatch', 'tool': tool,
                'goal_type': type(goal).__name__}
    if target_quaternion is not None:
        target_quaternion = _tile_target(target_quaternion, batch, seeds)
        if target_quaternion is None:
            return {'failure': 'goal_target_batch_mismatch', 'tool': tool,
                    'goal_type': type(goal).__name__}
    flat = positions.reshape(batch * seeds, dof)
    if fk is None:
        fk_position, fk_quaternion = tool_pose_from_joints(motion, names, flat, tool)
    else:
        fk_position, fk_quaternion = fk(names, flat)
    if fk_position is None or len(fk_position) != batch * seeds:
        return {'failure': 'fk_unavailable'}
    position_error, orientation_error = pose_errors(
        fk_position, fk_quaternion, target_position, target_quaternion)
    position_error = position_error.reshape(batch, seeds)
    orientation_error = orientation_error.reshape(batch, seeds)
    # Distance to the live state is only a tie-breaker among candidates that
    # already meet the tight target tolerance; it never widens that tolerance.
    distance = None
    if current is not None:
        reference = _native_array(getattr(current, 'position', None))
        if reference is not None and reference.size and reference.shape[-1] == dof:
            reference = reference.reshape(-1, dof)
            if len(reference) == 1:
                reference = np.repeat(reference, batch, axis=0)
            if len(reference) == batch:
                distance = np.abs(positions - reference[:, None, :]).max(axis=2)
    best, complete, accepted = select_exact_candidates(
        success, position_error, orientation_error, config, distance)
    if best is None:
        return {'failure': 'candidate_dimensions'}
    return {'names': names, 'positions': positions, 'batch': batch, 'seeds': seeds,
            'success': success, 'best': best, 'complete': complete, 'accepted': accepted,
            'position_error': position_error, 'orientation_error': orientation_error,
            'target_position': target_position.reshape(batch, seeds, 3),
            'target_quaternion': (None if target_quaternion is None
                                  else target_quaternion.reshape(batch, seeds, 4)),
            'fk_position': fk_position.reshape(batch, seeds, 3),
            'fk_quaternion': fk_quaternion.reshape(batch, seeds, 4)}


def collapse_selected_candidate(result, selection):
    """Replace the native seed set with the one FK-exact candidate per goal."""
    import numpy as np
    import torch
    from curobo.types import JointState

    positions = selection['positions']
    indices = np.asarray(selection['best'], dtype=int)
    batch = positions.shape[0]
    chosen = positions[np.arange(batch), indices][:, None, :]
    reference = getattr(getattr(result, 'js_solution', None), 'position', None)
    if reference is None:
        reference = getattr(result, 'solution', None)
    device = getattr(reference, 'device', None)
    dtype = getattr(reference, 'dtype', None)
    tensor = torch.as_tensor(chosen, device=device, dtype=dtype or torch.float32)
    result.js_solution = JointState.from_position(tensor, joint_names=selection['names'])
    try:
        # Keep both native result surfaces on the same single selected seed.
        # Some cuRobo versions expose `solution` as a read-only property; the
        # js_solution/vector pair above is what the native selector reads.
        result.solution = tensor
    except (AttributeError, TypeError, ValueError):
        pass
    success = getattr(result, 'success', None)
    if success is not None:
        # One seed remains per goal, and it is the accepted exact candidate.
        result.success = success.new_tensor(np.asarray(selection['complete'])[:, None])
    return result


def exact_line_selection_witness(selection, waypoint, config, tool, retry_used, previous_position=None):
    """Per-waypoint FK position and lateral residual for the evidence log."""
    import numpy as np

    rows, targets = [], []
    best, complete = selection['best'], selection['complete']
    position_error = selection['position_error']
    orientation_error = selection['orientation_error']
    batch = selection['batch']
    for row in range(batch):
        index = int(best[row])
        requested = selection['target_position'][row, 0]
        quaternion = selection['target_quaternion'][row, 0] if selection['target_quaternion'] is not None else None
        actual = selection['fk_position'][row, index]
        error = actual - requested
        lateral = axial = None
        if previous_position is not None:
            direction = requested - np.asarray(previous_position, dtype=float)
            length = float(np.linalg.norm(direction))
            if length > 1e-9:
                unit = direction / length
                axial = float(error @ unit)
                lateral = float(np.linalg.norm(error - axial * unit))
        rows.append({
            'waypoint': int(waypoint), 'row': int(row), 'tool': tool,
            'native_successes': int(selection['success'][row].sum()),
            'selected_seed': index,
            'requested_position': [float(value) for value in requested],
            'fk_position': [float(value) for value in actual],
            'position_error_m': float(position_error[row, index]),
            'orientation_error_rad': float(orientation_error[row, index]),
            'lateral_error_m': lateral, 'axial_error_m': axial,
            'position_tolerance_m': config['position_tolerance_m'],
            'orientation_tolerance_rad': config['orientation_tolerance_rad'],
            'frame': 'robot_base', 'exact': bool(complete[row]),
            'retry_used': bool(retry_used),
        })
        targets.append({
            'waypoint': int(waypoint), 'row': int(row), 'tool': tool,
            'position': [float(value) for value in requested],
            'quaternion': None if quaternion is None else [float(value) for value in quaternion],
        })
    return rows, targets


def exact_line_plan_witness(motion, plan, tool, targets, config, fk=None):
    """Measure the actual native joint plan's FK against the requested line.

    The first planned point is excluded from the lateral gate: the probe retime
    may prepend the live measured joint state, whose encoder FK is not the
    commanded target pose. Every IK waypoint was already gated by its own FK at
    solve time; this witness additionally proves the dispatched joint path stays
    on the commanded segment and reaches its endpoint.
    """
    import numpy as np

    names = list(getattr(plan, 'joint_names', None) or ())
    positions = _native_array(getattr(plan, 'position', None))
    if positions is None or positions.ndim != 2 or not names or not targets:
        return {'passed': False, 'reason': 'plan_unavailable', 'points': 0}
    if fk is None:
        fk_position, fk_quaternion = tool_pose_from_joints(motion, names, positions, tool)
    else:
        fk_position, fk_quaternion = fk(names, positions)
    if fk_position is None or len(fk_position) != len(positions):
        return {'passed': False, 'reason': 'plan_fk_unavailable', 'points': int(len(positions))}
    endpoint = np.asarray(targets[-1]['position'], dtype=float)
    endpoint_quaternion = targets[-1].get('quaternion')
    endpoint_quaternion = (None if endpoint_quaternion is None
                           else np.asarray(endpoint_quaternion, dtype=float)[None])
    endpoint_error, endpoint_angle = pose_errors(
        fk_position[-1:], fk_quaternion[-1:], endpoint[None], endpoint_quaternion)
    start = np.asarray(targets[0]['position'], dtype=float)
    direction = endpoint - start
    length = float(np.linalg.norm(direction))
    if length < 1e-9:
        lateral = np.linalg.norm(fk_position - endpoint, axis=1)
        axial = np.zeros(len(fk_position))
    else:
        unit = direction / length
        relative = fk_position - start
        axial = relative @ unit
        lateral = np.linalg.norm(relative - axial[:, None] * unit, axis=1)
    gate = slice(1, None) if len(lateral) > 1 else slice(0, None)
    gated_lateral = lateral[gate]
    gated_axial = axial[gate]
    overrun = float(max(0., float(gated_axial.max()) - length)) if length else 0.
    undershoot = float(max(0., -float(gated_axial.min())))
    limit = config['position_tolerance_m']
    passed = (float(endpoint_error[0]) <= limit
              and float(endpoint_angle[0]) <= config['orientation_tolerance_rad']
              and (not len(gated_lateral) or float(gated_lateral.max()) <= limit))
    stride = max(1, int(math.ceil(len(positions) / PROBE_EXACT_LINE_WITNESS_LIMIT)))
    samples = [{
        'index': int(index), 'fk_position': [float(value) for value in fk_position[index]],
        'axial_m': float(axial[index]), 'lateral_m': float(lateral[index]),
    } for index in range(0, len(positions), stride)]
    return {
        'passed': bool(passed), 'points': int(len(positions)),
        'endpoint_position_error_m': float(endpoint_error[0]),
        'endpoint_orientation_error_rad': float(endpoint_angle[0]),
        'max_lateral_m': float(gated_lateral.max()) if len(gated_lateral) else 0.,
        'axial_overrun_m': overrun, 'axial_undershoot_m': undershoot,
        'segment_length_m': length,
        'position_tolerance_m': limit,
        'orientation_tolerance_rad': config['orientation_tolerance_rad'],
        'frame': 'robot_base',
        'line_start': [float(value) for value in start],
        'line_end': [float(value) for value in endpoint],
        'samples': samples, 'reason': None if passed else 'exact_line_plan_off_target',
    }


def exact_line_endpoint_witness(motion, plan, tool, target, config):
    """Re-check the final dispatched (possibly retimed) plan's endpoint."""
    import numpy as np

    names = list(getattr(plan, 'joint_names', None) or ())
    positions = _native_array(getattr(plan, 'position', None))
    if positions is None or positions.ndim != 2 or not names or target is None:
        return {'passed': False, 'reason': 'endpoint_unavailable'}
    fk_position, fk_quaternion = tool_pose_from_joints(motion, names, positions[-1:], tool)
    if fk_position is None:
        return {'passed': False, 'reason': 'endpoint_fk_unavailable'}
    quaternion = target.get('quaternion')
    quaternion = None if quaternion is None else np.asarray(quaternion, dtype=float)[None]
    position_error, orientation_error = pose_errors(
        fk_position, fk_quaternion, np.asarray(target['position'], dtype=float)[None], quaternion)
    passed = (float(position_error[0]) <= config['position_tolerance_m']
              and float(orientation_error[0]) <= config['orientation_tolerance_rad'])
    return {'passed': bool(passed), 'position_error_m': float(position_error[0]),
            'orientation_error_rad': float(orientation_error[0]),
            'fk_position': [float(value) for value in fk_position[0]],
            'requested_position': [float(value) for value in target['position']],
            'reason': None if passed else 'exact_line_retimed_endpoint_off_target'}


def enforce_exact_line(motion, solver, solve, args, options, result, tool, config,
                       waypoint, allow_retry, retry_filter=None, fk=None):
    """FK-select the exact candidate, with one bounded tight-tolerance retry.

    The native solver's own stopping tolerance is the root cause of r18's
    residual, so a selection gate alone would reject every plan without ever
    giving the solver a chance to reach the target. When no continuous candidate
    meets the tight tolerance, run exactly one more native solve from the live
    joint state with the position/orientation tolerance temporarily tightened
    (all other native settings restored afterwards), then FK-select again.
    """
    goal = args[0] if args else options.get('goal', options.get('goal_tool_pose'))
    failures = []
    retry_used = False
    retry_settings = None
    retry_cause = None
    current = options.get('current_state')
    selection = exact_line_selection(motion, solver, result, goal, tool, config,
                                     fk=fk, current=current)
    if selection.get('failure') is not None or not bool(selection['complete'].all()):
        if allow_retry:
            retry_used = True
            if selection.get('failure') is not None:
                retry_cause = {'reason': selection['failure']}
            else:
                retry_cause = {
                    'reason': 'candidate_off_target',
                    'best_position_error_m': max(
                        float(selection['position_error'][row, int(selection['best'][row])])
                        for row in range(selection['batch'])),
                }
            settings = getattr(solver, 'config', None)
            saved = {}
            retry_settings = {}
            for name, key in (('position_tolerance', 'position_tolerance_m'),
                              ('orientation_tolerance', 'orientation_tolerance_rad')):
                value = getattr(settings, name, None) if settings is not None else None
                saved[name] = value
                if value is not None:
                    try:
                        setattr(settings, name, min(float(value), config[key]))
                        retry_settings[name] = float(getattr(settings, name))
                    except (AttributeError, TypeError, ValueError):
                        retry_settings[name] = None
            retry = None
            try:
                retry = solve_from_local_joint_seed(solver, solve, args, options)
            except Exception as error:
                failures.append({'waypoint': int(waypoint), 'reason': 'exact_retry_failed',
                                 'error': f'{type(error).__name__}: {error}'})
            finally:
                if settings is not None:
                    for name, value in saved.items():
                        if value is not None:
                            try:
                                setattr(settings, name, value)
                            except (AttributeError, TypeError, ValueError):
                                pass
            if retry is not None:
                if retry_filter is not None:
                    retry_filter(retry, options.get('current_state'))
                candidate = exact_line_selection(motion, solver, retry, goal, tool, config,
                                                 fk=fk, current=current)
                if candidate.get('failure') is None:
                    result, selection = retry, candidate
                else:
                    entry = {'waypoint': int(waypoint), 'retry_used': True,
                             'reason': candidate['failure']}
                    entry.update({key: value for key, value in candidate.items()
                                  if key in ('tool', 'goal_type', 'goal_attributes',
                                             'target_count')})
                    failures.append(entry)
    if selection.get('failure') is not None:
        if not any(item['waypoint'] == int(waypoint) for item in failures):
            entry = {'waypoint': int(waypoint), 'reason': selection['failure']}
            entry.update({key: value for key, value in selection.items()
                          if key in ('tool', 'goal_type', 'goal_attributes',
                                     'target_count')})
            failures.append(entry)
        return {'result': result, 'retry_used': retry_used, 'selection': None,
                'retry_settings': retry_settings, 'retry_cause': retry_cause,
                'failures': failures}
    if not bool(selection['complete'].all()):
        best_errors = [float(selection['position_error'][row, int(selection['best'][row])])
                       for row in range(selection['batch'])]
        failures.append({'waypoint': int(waypoint), 'reason': 'exact_candidate_unavailable',
                         'retry_used': retry_used,
                         'best_position_error_m': max(best_errors) if best_errors else None,
                         'position_tolerance_m': config['position_tolerance_m']})
        return {'result': result, 'retry_used': retry_used, 'selection': selection,
                'retry_settings': retry_settings, 'retry_cause': retry_cause,
                'failures': failures}
    return {'result': collapse_selected_candidate(result, selection),
            'retry_used': retry_used, 'selection': selection,
            'retry_settings': retry_settings, 'retry_cause': retry_cause,
            'failures': failures}


def record_render_sample(world):
    """Observe live and rendered wrists after rendering; never set a body pose."""
    if _controller is None or not world.is_playing():return
    now=float(world.current_time)
    if now-getattr(_controller,'_project_render_sample_time',-1)<.1-1e-5:return
    import numpy as np
    from pxr import UsdGeom
    import omni.usd
    from sim_backend import physics,to_numpy
    from scipy.spatial.transform import Rotation
    cache=UsdGeom.XformCache();stage=omni.usd.get_context().get_stage();links={}
    for side in ['l','r']:
        path='/G2/arm_'+side+'_end_link'
        p,q=_controller._get_object_pose(path)
        actual=np.eye(4);actual[:3,3]=to_numpy(p)
        actual[:3,:3]=Rotation.from_quat(to_numpy(q)[[1,2,3,0]]).as_matrix()
        usd=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
        links[side]={'physics':actual.tolist(),'usd':usd.tolist()}
    row={'sim_time':now,'links':links,'joint_positions':to_numpy(physics.get_joint_positions(_controller.ui_builder.articulation,as_torch=False)).tolist()}
    if not hasattr(_controller,'_project_render_samples'):
        _controller._project_render_samples=(Path(os.environ['GENIE_EPISODE_EVIDENCE'])/'render-motion-samples.jsonl').open('a',buffering=1)
    _controller._project_render_samples.write(json.dumps(row)+'\n')
    _controller._project_render_sample_time=now

def camera_stamp_for_render(requested, rendered, physics_dt):
    delta = rendered - requested
    if not all(math.isfinite(value) for value in (delta, physics_dt)) or not -1e-6 <= delta <= physics_dt + 1e-6:
        raise ValueError('Native render did not follow the matching physical capture')
    return requested


def pending_direct_cameras():
    if _controller is None:
        return ()
    return tuple(node for node in _controller.ros_publishers_persistent
                 if getattr(node, '_pending_capture_time', None) is not None)


def matching_camera_packet(data, previous_reference, requested, physics_dt):
    import numpy as np

    try:
        numerator, denominator = data['reference_time']
        reference = (int(numerator), int(denominator))
        previous_numerator, previous_denominator = previous_reference or (-1, 1)
        simulation_time = float(data['IsaacReadSimulationTime']['simulationTime'])
        rgb = data['rgb']['data']
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    fresh_reference = reference[0] * previous_denominator > previous_numerator * reference[1]
    # The two native clocks accumulate float32 and float64 time differently.
    matching_step = math.isclose(simulation_time, requested, rel_tol=0., abs_tol=physics_dt / 100)
    valid_rgb = (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8
                 and rgb.ndim == 3 and rgb.size > 0 and rgb.shape[2] in (3, 4))
    if reference[1] <= 0 or not (fresh_reference and matching_step and valid_rgb):
        return None
    return {'reference_time': reference, 'simulation_time': simulation_time, 'rgb': rgb[:, :, :3]}


def capture_exact_camera_packets(world, render_only, writers):
    """Acquire fresh RGB and render-clock metadata from each Writer's same-frame payload."""
    requested = world.current_time
    step = world.current_time_step_index
    physics_dt = world.get_physics_dt()
    before = [tuple((writer.get_data() or {}).get('reference_time') or ()) for writer in writers]
    for attempt in range(1, 5):
        for writer in writers:
            writer.schedule_write()
        render_only()
        if (world.current_time, world.current_time_step_index) != (requested, step):
            raise RuntimeError('Render-only camera capture advanced physics')
        payloads = [writer.get_data() for writer in writers]
        packets = [matching_camera_packet(data, ref, requested, physics_dt) for data, ref in zip(payloads, before)]
        if all(packet is not None for packet in packets):
            for packet in packets:
                packet['rgb'] = packet['rgb'].copy()
            return packets, attempt
    times = [(data or {}).get('IsaacReadSimulationTime') for data in payloads]
    raise RuntimeError(f'No matching RGB packets for step {step} at {requested:.9f} s, observed {times}')


def prepare_exact_camera_samples(world, render_only, update_camera_poses):
    if _controller is None or not _controller.publish_ros or not world.is_playing():
        return None
    cameras = tuple(node for node in _controller.ros_publishers_persistent
                    if getattr(node, 'project_direct_camera', False) and node.capture_due)
    if not cameras:
        return None
    if len(cameras) != 3 or any(not hasattr(node, '_project_camera_writer') for node in cameras):
        raise RuntimeError('Exact render capture requires all three RGB cameras on the same recording tick')
    update_camera_poses(_controller, force=True)
    packets, attempts = capture_exact_camera_packets(world, render_only, [node._project_camera_writer for node in cameras])
    return {'cameras': cameras, 'packets': packets, 'sim_time': world.current_time,
            'physics_step': world.current_time_step_index, 'attempts': attempts}


def publish_exact_camera_samples(world, prepared):
    pending = pending_direct_cameras()
    if prepared is None and not pending:
        return
    if (prepared is None or pending != prepared['cameras']
            or any(node._pending_capture_time != prepared['sim_time'] for node in pending)):
        raise RuntimeError('Verified camera packets and native state capture do not share the requested stamp')
    if len(pending) != 3 or len(prepared['packets']) != len(pending):
        raise RuntimeError('Publication requires a complete three-camera capture')
    stamp = prepared['sim_time']
    physics_dt = world.get_physics_dt()
    camera_stamp_for_render(stamp, world.current_time, physics_dt)
    # Finish encoding every camera before publishing any JPEG for this state.
    messages = [node.encode_exact_message(stamp, packet['rgb']) for node, packet in zip(pending, prepared['packets'])]
    rows = []
    for node, packet, message in zip(pending, prepared['packets'], messages):
        node._publisher.publish(message)
        node._pending_capture_time = None
        rows.append({'topic': node._topic, 'header_sim_time_s': stamp, 'world_sim_time_after_render_s': stamp,
                     'physics_dt_s': physics_dt, 'capture_physics_step': prepared['physics_step'],
                     'render_attempts': prepared['attempts'], 'render_reference_time': packet['reference_time'],
                     'render_sim_time_s': packet['simulation_time']})
    write_camera_render_boundary(rows)


def write_camera_render_boundary(rows):
    with (Path(os.environ['GENIE_EPISODE_EVIDENCE']) / 'camera-render-boundary.jsonl').open('a') as journal:
        for frame in rows:
            journal.write(json.dumps(frame) + '\n')


def publish_pending_camera_samples(world):
    cameras = pending_direct_cameras()
    if not cameras:
        return
    render_time = float(world.current_time)
    physics_dt = float(world.get_physics_dt())
    rows = [camera.publish_rendered_sample(render_time, physics_dt) for camera in cameras]
    write_camera_render_boundary(rows)


def install_direct_camera_recording(record_handler, controller, *, exact_render=False):
    """Publish the renderer's exact RGB sample as JPEG without a relay queue."""
    global _controller
    import inspect
    import cv2
    import numpy as np
    from sensor_msgs.msg import CompressedImage
    from common.base_utils.ros_nodes.sim_ros_node import SimPubRosNode,QOS_PROFILE_VOLATILE
    from server.ros_publisher import camera

    if 'GENIE_DIRECT_COMPRESSED_CAMERA' not in inspect.getsource(record_handler):
        raise RuntimeError('The native recorder needs the project direct-camera relay guard')
    _controller = controller

    class DirectCameraPublisher(SimPubRosNode):
        project_direct_camera = True

        def __init__(self, topic, get_msg_callback, frame_id, robot_name='G1_120s',
                     node_name='image_pub_node', step_size=1):
            super().__init__(CompressedImage, topic+'_compressed', get_msg_callback,
                             frame_id, robot_name, node_name, step_size)
            self._pending_capture_time = None

        def reset_publish_phase(self):
            super().reset_publish_phase()
            self._pending_capture_time = None

        @property
        def capture_due(self):
            return self._cur_step + 1 >= self._step_size

        def tick(self, current_time):
            # RGB sampling waits for the render which follows joint/TF capture.
            self._cur_step += 1
            if self._cur_step >= self._step_size:
                if self._pending_capture_time is not None:
                    raise RuntimeError('Cannot label a new capture before the previous scene rendered')
                self._cur_step = 0
                self._pending_capture_time = float(current_time)

        def publish_rendered_sample(self, render_time, physics_dt):
            requested = camera_stamp_for_render(self._pending_capture_time, render_time, physics_dt)
            self._cur_step = self._step_size - 1
            try:
                super().tick(requested)
            finally:
                self._pending_capture_time = None
            return {'topic': self._topic, 'header_sim_time_s': requested,
                    'world_sim_time_after_render_s': render_time, 'physics_dt_s': physics_dt}

        def create_publisher(self, message_type, topic, qos_profile, **kwargs):
            return super().create_publisher(message_type, topic, QOS_PROFILE_VOLATILE, **kwargs)

        def encode_exact_message(self, stamp, rgb):
            sec = int(stamp)
            self._header.stamp.sec = sec
            self._header.stamp.nanosec = int((stamp - sec) * 1e9)
            return self.handle_msg(rgb)

        def destroy_node(self):
            writer = getattr(self, '_project_camera_writer', None)
            if writer is not None:
                writer.detach()
            return super().destroy_node()

        def handle_msg(self, rgb):
            bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            ok, image = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError('Could not encode the live rendered frame')
            msg = CompressedImage()
            msg.header = self._header
            msg.format = 'rgb8; jpeg compressed bgr8'
            msg.data = image.reshape(-1)
            return msg

    camera.ImagePubRosNode = DirectCameraPublisher
    os.environ['GENIE_DIRECT_COMPRESSED_CAMERA'] = '1'
    recording = {'mode':'single_hop_jpeg','quality':95,'qos_history':'keep_last',
                 'qos_reliability':'reliable','qos_depth':QOS_PROFILE_VOLATILE.depth,
                 'sampling':'after_native_render_of_capture_step',
                 'controller_source':inspect.getsourcefile(record_handler)}
    if exact_render:
        import omni.replicator.core as rep

        class CameraPacketWriter(rep.Writer):
            def __init__(self):
                self.annotators = [rep.AnnotatorRegistry.get_annotator('rgb', device='cpu', do_array_copy=True),
                                   rep.AnnotatorRegistry.get_annotator('IsaacReadSimulationTime',
                                                                     init_params={'resetOnStop': True})]

            def write(self, data):
                # Replicator keeps the complete packet accessible through Writer.get_data().
                pass

        def publish_rgb_with_render_time(sensor, step_size, topic=''):
            frame_id = sensor.prim_path.rsplit('/', 1)[-1]
            node = DirectCameraPublisher(topic or f'/{frame_id}_rgb', None, frame_id,
                                         node_name=f'{frame_id}_rgb_node', step_size=step_size)
            writer = CameraPacketWriter()
            writer.attach(sensor.get_render_product_path(), trigger=None)
            node._project_camera_writer = writer
            return node

        camera.publish_rgb = publish_rgb_with_render_time
        recording['render_provenance'] = 'replicator_writer_simulation_time'
    return recording


def wait_for_recording_subscribers(nodes, timeout_s=15.):
    import time

    sensors = {node._topic:node._publisher for node in nodes
               if getattr(node,'project_direct_camera',False) or getattr(node,'_topic',None) in ('/joint_states','/tf')}
    if len(sensors) != 5:
        raise RuntimeError('Expected three cameras, joint states and TF for recorded collection')
    started = time.monotonic()
    while True:
        peers = {topic:publisher.get_subscription_count() for topic,publisher in sensors.items()}
        elapsed = time.monotonic()-started
        if all(peers.values()) or elapsed >= timeout_s:
            return {'passed':all(peers.values()),'wait_s':elapsed,'matched_subscribers':peers}
        time.sleep(.05)


def install():
    from server.motion_generator.motion_gen_reacher import CuroboMotion
    from server.command_controller import CommandController
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics
    import omni.usd
    from isaacsim.core.api.controllers.articulation_controller import ArticulationController
    from isaacsim.core.api import World
    from sim_backend import physics, to_numpy
    import numpy as np
    from scipy.spatial.transform import Rotation
    balance_path='/World/Objects/balance/entity'
    def balance_scene(stage):
        return bool(stage.GetPrimAtPath(balance_path+'/DoorSlide'))

    def planner_collider(prim):
        marker=prim.GetAttribute('chemlab:plannerCollider')
        return prim.HasAPI(UsdPhysics.CollisionAPI) or bool(marker and marker.Get())

    def author_balance_proxies(stage):
        roots=[balance_path,'/World/Table','/World/Objects/medicine_vial/entity']
        for path in roots:
            root=stage.GetPrimAtPath(path)
            if not root:continue
            colliders=[p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.CollisionAPI)
                       and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
            for collider in colliders:
                proxy_path=collider.GetPath().AppendChild('PlannerCollider')
                if stage.GetPrimAtPath(proxy_path):continue
                if collider.IsA(UsdGeom.Cube):
                    half=UsdGeom.Cube(collider).GetSizeAttr().Get()/2
                    xy=[(-half,-half),(half,-half),(half,half),(-half,half)]
                elif collider.IsA(UsdGeom.Cylinder):
                    cylinder=UsdGeom.Cylinder(collider)
                    if cylinder.GetAxisAttr().Get()!='Z':raise ValueError('Balance proxy cylinders must be Z-up')
                    half=cylinder.GetHeightAttr().Get()/2
                    radius=cylinder.GetRadiusAttr().Get()/np.cos(np.pi/16.)
                    xy=[(radius*np.cos(a),radius*np.sin(a)) for a in np.arange(16)*np.pi/8.]
                else:continue
                count=len(xy)
                points=[Gf.Vec3f(x,y,z) for z in (-half,half) for x,y in xy]
                faces=[(0,i+1,i) for i in range(1,count-1)]+[(count,count+i,count+i+1) for i in range(1,count-1)]
                for i in range(count):
                    j=(i+1)%count
                    faces.extend(((i,j,count+j),(i,count+j,count+i)))
                proxy=UsdGeom.Mesh.Define(stage,proxy_path)
                proxy.CreatePointsAttr(points);proxy.CreateFaceVertexCountsAttr([3]*len(faces))
                proxy.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
                proxy.CreateSubdivisionSchemeAttr('none');proxy.MakeInvisible()
                proxy.GetPrim().CreateAttribute('chemlab:plannerCollider',Sdf.ValueTypeNames.Bool).Set(True)

    original_extract=CuroboMotion._extract_cached_obstacles
    def extract_physical_world(self,*args,**kwargs):
        stage=omni.usd.get_context().get_stage()
        if balance_scene(stage):author_balance_proxies(stage)
        result=original_extract(self,*args,**kwargs)
        # The phone scene contains a 100 m photographic HDR enclosure. It has
        # no PhysX CollisionAPI, but the USD mesh parser registers it as a solid
        # enclosing every robot pose. Exclude only this proven render backdrop;
        # keep the real table, task geometry and all enabled physical colliders.
        stage=omni.usd.get_context().get_stage();excluded=[]
        for path in list(CuroboMotion.cached_obstacle_info):
            hdr=path.startswith('/World/hdr_backdrop/')
            chemlab=path.startswith(balance_path+'/') and balance_scene(stage)
            if not (hdr or chemlab):continue
            prim=stage.GetPrimAtPath(path)
            if not prim:raise RuntimeError('Missing render prim during collision audit: '+path)
            enabled=prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
            if enabled or (chemlab and planner_collider(prim)):continue
            reason='render_only_hdr_backdrop_without_enabled_physical_collision' if hdr else 'chemlab_visual_mesh_without_physical_collision'
            excluded.append({'path':path,'reason':reason})
            CuroboMotion.cached_obstacle_info.pop(path)
        evidence=Path(os.environ['GENIE_EPISODE_EVIDENCE']);evidence.mkdir(parents=True,exist_ok=True)
        policy=evidence/'planner-geometry-policy.json'
        previous=json.loads(policy.read_text()).get('excluded_render_only',[]) if policy.exists() else []
        excluded=list({r['path']:r for r in previous+excluded}.values())
        policy.write_text(json.dumps({'excluded_render_only':excluded,
            'retained_obstacle_paths':sorted(CuroboMotion.cached_obstacle_info),'physical_geometry_modified':False},indent=2))
        return result
    CuroboMotion._extract_cached_obstacles=extract_physical_world
    original_motion_init=CuroboMotion.__init__
    # The full isolated centrifuge scene exposes 47 planner meshes
    # (collection-runs/centrifuge-cycle-v2-t1: server_1.log "Processing mesh 47/47"
    # and evidence/planner-geometry-policy.json retained_obstacle_paths), but native
    # CuroboMotion.__init__ hardcodes n_obstacle_mesh=30 and loads the scene inside
    # that same constructor. Widen only the mesh cache, only for this exact scene,
    # for the duration of the native constructor, then restore its class descriptor.
    CENTRIFUGE_SCENE='/World/Objects/centrifuge/entity'
    CENTRIFUGE_PLANNER_MESH_CACHE=64

    def full_centrifuge_scene(stage):
        return bool(stage) and all(stage.GetPrimAtPath(path) for path in
            (CENTRIFUGE_SCENE,CENTRIFUGE_SCENE+'/lid_joint',CENTRIFUGE_SCENE+'/rotor_joint'))

    def centrifuge_mesh_cache_guard():
        if not full_centrifuge_scene(omni.usd.get_context().get_stage()):return None
        from curobo.motion_planner import MotionPlannerCfg
        descriptor=MotionPlannerCfg.__dict__.get('create')
        original_create=getattr(MotionPlannerCfg,'create')
        creates=[]
        def create_with_mesh_cache(*create_args,**create_options):
            cache=create_options.get('collision_cache')
            if isinstance(cache,dict) and isinstance(cache.get('mesh'),int):
                widened=dict(cache);native_mesh=widened['mesh']
                widened['mesh']=max(native_mesh,CENTRIFUGE_PLANNER_MESH_CACHE)
                create_options['collision_cache']=widened
                creates.append({'native_mesh_cache':native_mesh,'mesh_cache':widened['mesh'],
                    'obb_cache_unchanged':True,
                    'native_obb_cache':cache.get('obb',cache.get('cuboid',cache.get('primitive'))),
                    'forwarded_obb_cache':widened.get('obb',widened.get('cuboid',widened.get('primitive')))})
            return original_create(*create_args,**create_options)
        MotionPlannerCfg.create=create_with_mesh_cache
        def restore():
            # Descriptor first: evidence failures must never leave the class patched.
            if descriptor is None:del MotionPlannerCfg.create
            else:setattr(MotionPlannerCfg,'create',descriptor)
            evidence=os.environ.get('GENIE_EPISODE_EVIDENCE')
            if not creates or not evidence:return
            try:
                cached=getattr(CuroboMotion,'cached_obstacle_info',{}) or {}
                policy={'scene':CENTRIFUGE_SCENE,'scene_gate_joints':['lid_joint','rotor_joint'],
                    'native_default_mesh_cache':creates[0]['native_mesh_cache'],
                    'mesh_cache_capacity':CENTRIFUGE_PLANNER_MESH_CACHE,
                    'scene_mesh_obstacles':sum(info.get('type')=='mesh' for info in cached.values()
                        if isinstance(info,dict)),
                    'obb_cache_modified':False,'class_descriptor_restored':True,
                    'planner_creates':creates}
                path=Path(evidence)/'planner-mesh-cache-policy.json'
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(policy,indent=2))
            except OSError:pass
        return restore

    def motion_init(self,*args,**kwargs):
        restore=centrifuge_mesh_cache_guard()
        try:
            if os.environ.get('GENIE_BALANCE_FAST_WARMUP')=='1':
                from server.motion_generator.motion_gen_reacher import BatchMotionPlanner
                warmup=BatchMotionPlanner.warmup
                def pilot_warmup(planner,*unused,**options):
                    # Let cuRobo build its CUDA graphs on the first real motion.
                    return None
                BatchMotionPlanner.warmup=pilot_warmup
                try:original_motion_init(self,*args,**kwargs)
                finally:BatchMotionPlanner.warmup=warmup
            else:original_motion_init(self,*args,**kwargs)
        finally:
            if restore:restore()
        self.max_attempts=int(os.environ.get('GENIE_PLANNER_MAX_ATTEMPTS','8'))
        self.plan_config.max_attempts=self.max_attempts
        self._reach_settle_max_delay_s=2.0
    CuroboMotion.__init__=motion_init
    native_pose_plan=CuroboMotion.calculate_ik_goal
    def xpr_pose_plan(self,*args,**kwargs):
        result=native_pose_plan(self,*args,**kwargs)
        stage=omni.usd.get_context().get_stage()
        if (stage.GetPrimAtPath(balance_path+'/door_top') and self._active_is_right
                and self.success and self.cmd_plan is not None):
            from xpr_path_planner import coupled_mask
            positions=to_numpy(self.cmd_plan.position)
            if not coupled_mask(positions,list(self.cmd_plan.joint_names)).all():
                self.cmd_plan=None
                self.reached=True
                self.success=False
        return result
    CuroboMotion.calculate_ik_goal=xpr_pose_plan
    original_slowdown=CommandController._resolve_slowdown_factor
    def bounded_speed(self,user_factor):
        # Native 1.34 s paths requested multi-radian wrist changes that the
        # physical drives could not follow. Resample commands without setting q.
        slowdown = original_slowdown(self,user_factor)
        stage = omni.usd.get_context().get_stage()
        return slowdown * 4.0 if stage and balance_scene(stage) else slowdown
    CommandController._resolve_slowdown_factor=bounded_speed
    original_apply=ArticulationController.apply_action
    journal_path=Path(os.environ['GENIE_EPISODE_EVIDENCE'])/'native-control-commands.jsonl'
    journal_path.parent.mkdir(parents=True,exist_ok=True)
    journal=journal_path.open('a',buffering=1)
    strict_wrist = os.environ.get('GENIE_ENFORCE_G2_COUPLED_WRIST') == '1'
    guard_local = os.environ.get('GENIE_GUARD_LOCAL_JOINT_BRANCH') == '1'
    transport = None
    if strict_wrist or guard_local:
        original_paths = CuroboMotion._extract_candidate_paths

        def filter_g2_wrist(self, solution, flags, *, in_batch=False):
            before = int(flags.sum().item())
            flags.copy_(g2_trajectory_candidate_mask(solution.joint_names, solution.position, flags))
            remaining = int(flags.sum().item())
            witness = {'sim_time': float(World.instance().current_time),
                       'native_valid_candidates': before, 'wrist_compliant_candidates': remaining,
                       'coupled_limit_rad': G2_COUPLED_WRIST_LIMIT_RAD,
                       'stage': 'optimizer_attempt' if in_batch else 'final_selection'}
            with (journal_path.parent / 'coupled-wrist-plan-candidates.jsonl').open('a') as stream:
                stream.write(json.dumps(witness) + '\n')
            if not remaining and not in_batch:
                self.cmd_plan = None
                self.cmd_idx = 0
                raise ValueError('No collision-checked candidate also satisfies G2 coupled wrist limits')

        def filter_transport(self, solution, flags, request):
            from curobo.types import JointState

            tool = f"gripper_{request['arm'][0]}_center_link"
            current, _ = self._get_current_joint_state()
            names = list(current.joint_names)

            def tool_poses(joints):
                fk = self.planner.compute_kinematics(joints)
                pose = fk.tool_poses.get_link_pose(tool)
                return tool_pose_matrices(to_numpy(pose.position), to_numpy(pose.quaternion))

            predicted = request['world_from_robot'] @ tool_poses(current[0:1])[0]
            measured = request['live_tool_world']
            position_error = float(np.linalg.norm(predicted[:3, 3] - measured[:3, 3]))
            rotation_error = float(Rotation.from_matrix(predicted[:3, :3].T @ measured[:3, :3]).magnitude())
            if position_error > .003 or rotation_error > .03:
                raise ValueError(f'Transport clearance frame mismatch {position_error:.6f} m, {rotation_error:.6f} rad')
            fixture_from_robot = request['fixture_from_robot']
            paths = solution.position.reshape(-1, *solution.position.shape[-2:])
            mask = to_numpy(flags).reshape(-1).copy()
            if len(paths) != len(mask):
                raise ValueError('Native transport candidate count mismatch')
            clearances = []
            for i in np.flatnonzero(mask):
                joints = JointState.from_position(paths[i], joint_names=solution.joint_names).reorder(names)
                poses = fixture_from_robot @ tool_poses(joints)
                clearance = swept_payload_clearance(poses, request['payload_in_tool'],
                                                     request['payload_bounds'], request['fixture_bounds'])
                clearances.append(clearance)
                mask[i] = clearance >= request['margin_m']
            flags.logical_and_(flags.new_tensor(mask.reshape(flags.shape)))
            with (journal_path.parent / 'held-transport-clearance.jsonl').open('a') as stream:
                stream.write(json.dumps({
                    'sim_time': float(World.instance().current_time), 'arm': request['arm'],
                    'position_frame_error_m': position_error, 'rotation_frame_error_rad': rotation_error,
                    'margin_m': request['margin_m'], 'clearances_m': clearances,
                    'accepted_candidates': int(mask.sum())}) + '\n')
            if not mask.any():
                # The native failure path restores its temporary collision filters.
                self.cmd_plan = None
                self.cmd_idx = 0
                raise ValueError('No native path keeps the held object clear of the registered fixture')

        def extract_guarded_paths(self, result):
            if result is None or result.js_solution is None:
                return original_paths(self, result)
            if strict_wrist and 'G2' in self.robot_prim_path:
                # Filter before the native selector can fall back to unfiltered seeds.
                filter_g2_wrist(self, result.js_solution, result.success)
            if transport is not None:
                filter_transport(self, result.js_solution, result.success, transport)
            return original_paths(self, result)

        CuroboMotion._extract_candidate_paths = extract_guarded_paths
    if strict_wrist:
        original_endpoints = CuroboMotion.solve_batch_ik

        def solve_wrist_compatible_endpoints(self, positions, rotations, active_ee_name, output_link_pose=False):
            if 'G2' not in self.robot_prim_path:
                return original_endpoints(self, positions, rotations, active_ee_name, output_link_pose)
            import torch
            from curobo.types import JointState

            solver = self.planner.ik_solver
            solve = solver.solve_pose

            def solve_eligible(goal, **options):
                options['return_seeds'] = min(8, solver.config.num_seeds)
                result = solve(goal, **options)
                joints = result.js_solution
                native = to_numpy(result.success)
                indices, accepted = g2_endpoint_ik_seed(joints.joint_names, to_numpy(joints.position), native)
                device = joints.position.device
                row = torch.arange(len(indices), device=device)
                column = torch.as_tensor(indices, device=device, dtype=torch.long)
                chosen = joints.position[row, column][:, None, :].contiguous()
                result.js_solution = JointState.from_position(chosen, joint_names=joints.joint_names)
                result.success = result.success.new_tensor(accepted[:, None])
                with (journal_path.parent / 'coupled-wrist-endpoint-ik.jsonl').open('a') as stream:
                    stream.write(json.dumps({
                        'sim_time': float(World.instance().current_time), 'tool': active_ee_name,
                        'batch_size': len(indices), 'seeds_returned': int(native.shape[-1]),
                        'native_reachable_count': int(native.any(axis=1).sum()),
                        'wrist_reachable_count': int(accepted.sum()),
                        'wrist_seed_substitutions': int((indices > 0).sum()),
                    }) + '\n')
                return result

            solver.solve_pose = solve_eligible
            try:
                return original_endpoints(self, positions, rotations, active_ee_name, output_link_pose)
            finally:
                solver.solve_pose = solve

        CuroboMotion.solve_batch_ik = solve_wrist_compatible_endpoints
        original_calculate = CuroboMotion.calculate_ik_goal

        def calculate_with_wrist_filter(self, *args, **kwargs):
            if 'G2' not in self.robot_prim_path:
                return original_calculate(self, *args, **kwargs)
            solver = self.planner.trajopt_solver
            solve = solver.solve_pose

            def solve_admissible(*call_args, **call_kwargs):
                result = solve(*call_args, **call_kwargs)
                if result is not None and result.js_solution is not None and result.success.any():
                    # The batch planner retains the first successful path per target.
                    # Exclude wrist violations before it locks that batch entry.
                    filter_g2_wrist(self, result.js_solution, result.success, in_batch=True)
                return result

            solver.solve_pose = solve_admissible
            try:
                return original_calculate(self, *args, **kwargs)
            finally:
                solver.solve_pose = solve

        CuroboMotion.calculate_ik_goal = calculate_with_wrist_filter
    if guard_local:
        original_follow = CuroboMotion.follow_trajectory

        def guarded_follow(self, *args, **kwargs):
            if 'G2' not in self.robot_prim_path:
                return original_follow(self, *args, **kwargs)
            solver = self.planner.ik_solver
            solve = solver.solve_pose
            rejected_candidates = 0
            seed_attempts = 0
            waypoint_solves = 0
            first_unsolved = None
            # Probe-only narrow stage marker. Unset for every other task, so the
            # native planning path is byte-for-byte unchanged there.
            exact = probe_exact_line_target()
            exact_tool = None
            exact_waypoints = []
            exact_targets = []
            exact_failures = []
            exact_retries = 0
            exact_plan = None
            exact_endpoint = None
            exact_retry_settings = None
            exact_retry_causes = []
            if exact is not None:
                arm = kwargs.get('arm')
                if arm is None:
                    arm = kwargs.get('is_right')
                if arm is None and len(args) > 2:
                    arm = args[2]
                exact_tool, _ = exact_line_tool(self, arm)

            def filter_local(result, current):
                nonlocal rejected_candidates
                allowed = continuous_ik_candidates(current.joint_names, to_numpy(result.solution),
                                                   to_numpy(current.position))
                mask = result.success.new_tensor(allowed)
                if strict_wrist:
                    mask &= g2_coupled_wrist_mask(current.joint_names, result.solution)
                native_count = int(result.success.sum().item())
                result.success.logical_and_(mask)
                count = int(result.success.sum().item())
                rejected_candidates += native_count - count
                return native_count, count

            def solve_continuous(*call_args, **call_kwargs):
                nonlocal seed_attempts, waypoint_solves, first_unsolved
                nonlocal exact_retries, exact_retry_settings
                result = solve(*call_args, **call_kwargs)
                current = call_kwargs.get('current_state')
                if current is None:
                    if exact is not None:
                        exact_failures.append({'waypoint': int(waypoint_solves),
                                               'reason': 'current_state_unavailable'})
                    return result
                waypoint = waypoint_solves
                waypoint_solves += 1
                raw, retained = filter_local(result, current)
                if raw and not retained and seed_attempts < 4:
                    seed_attempts += 1
                    retry = solve_from_local_joint_seed(solver, solve, call_args, call_kwargs)
                    seeded_raw, seeded_retained = filter_local(retry, current)
                    with (journal_path.parent / 'locally-seeded-ik.jsonl').open('a') as stream:
                        stream.write(json.dumps({'sim_time': float(World.instance().current_time),
                            'initial_native_successes': raw, 'seeded_native_successes': seeded_raw,
                            'seeded_continuous_wrist_successes': seeded_retained,
                            'attempt_in_local_plan': seed_attempts}) + '\n')
                    if seeded_retained:
                        result = retry
                        retained = seeded_retained
                if not retained and first_unsolved is None:
                    first_unsolved = {'waypoint': waypoint, 'native_ik_solutions': raw,
                                      'joint_filtered_solutions': retained}
                if exact is not None:
                    outcome = enforce_exact_line(
                        self, solver, solve, call_args, call_kwargs, result, exact_tool,
                        exact, waypoint,
                        allow_retry=exact_retries < PROBE_EXACT_LINE_MAX_RETRIES,
                        retry_filter=filter_local)
                    exact_retries += int(outcome['retry_used'])
                    if outcome.get('retry_settings') is not None:
                        exact_retry_settings = outcome['retry_settings']
                    if outcome.get('retry_cause') is not None:
                        exact_retry_causes.append(
                            {'waypoint': int(waypoint), **outcome['retry_cause']})
                    exact_failures.extend(outcome['failures'])
                    if outcome['selection'] is not None:
                        previous = exact_targets[-1]['position'] if exact_targets else None
                        rows, targets = exact_line_selection_witness(
                            outcome['selection'], waypoint, exact, exact_tool,
                            outcome['retry_used'], previous)
                        exact_waypoints.extend(rows)
                        exact_targets.extend(targets)
                    result = outcome['result']
                return result

            solver.solve_pose = solve_continuous
            try:
                result = original_follow(self, *args, **kwargs)
            finally:
                solver.solve_pose = solve
            plan = self.cmd_plan
            witness = {}
            retimed_factor = 1.
            probe_step = 0.
            if self.success and plan is not None:
                measured = to_numpy(physics.get_joint_positions(self.robot, as_torch=False)).reshape(-1)
                names = physics.get_dof_names(self.robot)
                plan_positions = to_numpy(plan.position)
                witness = largest_arm_joint_step(plan.joint_names, plan_positions, names, measured)
                if exact is not None:
                    # Measure the path the native follower actually built, before
                    # retiming changes only its time parametrisation.
                    exact_plan = exact_line_plan_witness(
                        self, plan, exact_tool, exact_targets, exact)
                stage = omni.usd.get_context().get_stage()
                top_balance = bool(stage and stage.GetPrimAtPath(balance_path+'/door_top'))
                probe_step = probe_retime_step()
                # A valid Cartesian branch can still exceed the archived G2
                # joint velocity limit within a single 120 Hz drive interval.
                # Increase its duration before dispatch on the same joint path.
                if top_balance and .040 < witness['step_rad'] <= MAX_LOCAL_ARM_JOINT_STEP_RAD:
                    retimed_factor = float(np.ceil(witness['step_rad']/.040))
                    self.cmd_plan = self._resample_cmd_plan(plan, retimed_factor)
                    plan_positions = to_numpy(self.cmd_plan.position)
                    witness = largest_arm_joint_step(plan.joint_names, plan_positions, names, measured)
                    witness['weighing_command_rate_passed'] = witness['step_rad'] <= .040 + 1e-6
                elif 0. < probe_step < witness['step_rad'] <= MAX_LOCAL_ARM_JOINT_STEP_RAD:
                    # Probe-scoped slowdown: resample the native joint plan itself so
                    # the drives receive the slower command, not just more waypoints.
                    # The native resampler follows only the plan's own waypoints, so
                    # the live measured start is prepended first; otherwise the first
                    # command keeps its full measured->waypoint step at any factor.
                    plan, retimed_factor, witness = probe_retimed_plan(
                        self, plan, names, measured, probe_step)
                    self.cmd_plan = plan
                    plan_positions = to_numpy(plan.position)
                if probe_step > 0.:
                    witness['probe_retime_target_rad'] = probe_step
                    witness['probe_retime_passed'] = witness['step_rad'] <= probe_step + 1e-6
                if strict_wrist:
                    witness['coupled_wrist_passed'] = bool(g2_coupled_wrist_mask(plan.joint_names, plan_positions).all())
                if exact is not None:
                    exact_endpoint = exact_line_endpoint_witness(
                        self, plan, exact_tool,
                        exact_targets[-1] if exact_targets else None, exact)
            passed = bool(witness) and witness['step_rad'] <= MAX_LOCAL_ARM_JOINT_STEP_RAD
            passed = passed and witness.get('coupled_wrist_passed', True)
            passed = passed and witness.get('weighing_command_rate_passed', True)
            passed = passed and witness.get('probe_retime_passed', True)
            exact_passed = True
            if exact is not None:
                # Fail closed: no exact target, a missing per-waypoint FK answer,
                # or a plan/retimed endpoint that does not reach the requested
                # pose all keep the joint plan from being dispatched.
                exact_passed = (bool(exact_plan and exact_plan.get('passed'))
                                and bool(exact_endpoint and exact_endpoint.get('passed'))
                                and not exact_failures)
                witness['exact_line'] = {
                    'armed': True, 'phase': exact['phase'], 'tool': exact_tool,
                    'position_tolerance_m': exact['position_tolerance_m'],
                    'orientation_tolerance_rad': exact['orientation_tolerance_rad'],
                    'retries': exact_retries, 'waypoint_count': len(exact_targets),
                    'retry_solver_tolerances': exact_retry_settings,
                    'retry_causes': exact_retry_causes,
                    'failures': exact_failures,
                    'plan': None if exact_plan is None else {
                        key: value for key, value in exact_plan.items() if key != 'samples'},
                    'retimed_endpoint': exact_endpoint,
                    'passed': bool(exact_passed),
                }
                with (journal_path.parent / 'probe-exact-line.jsonl').open('a') as stream:
                    sim_time = float(World.instance().current_time)
                    for row in exact_waypoints[:PROBE_EXACT_LINE_WITNESS_LIMIT]:
                        stream.write(json.dumps({**row, 'stage': 'ik', 'sim_time': sim_time}) + '\n')
                    stream.write(json.dumps({
                        'stage': 'plan', 'sim_time': sim_time, 'phase': exact['phase'],
                        'tool': exact_tool, 'retries': exact_retries,
                        'retry_solver_tolerances': exact_retry_settings,
                        'retry_causes': exact_retry_causes,
                        'waypoint_count': len(exact_targets), 'failures': exact_failures,
                        'plan': exact_plan, 'retimed_endpoint': exact_endpoint,
                        'passed': bool(exact_passed)}) + '\n')
            passed = passed and exact_passed
            record = {'passed': passed, **witness, 'limit_rad': MAX_LOCAL_ARM_JOINT_STEP_RAD,
                      'retimed_factor': retimed_factor, 'retime_target_rad': probe_step or None,
                      'ik_candidates_rejected_by_continuity': rejected_candidates,
                      'local_seed_attempts': seed_attempts, 'first_unsolved_waypoint': first_unsolved,
                      'sim_time': float(World.instance().current_time)}
            with (journal_path.parent / 'local-joint-plan-continuity.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            if not passed:
                # The native follower has only constructed a plan at this point.
                # Reject it before the first drive command is issued.
                self.cmd_plan = None
                self.cmd_idx = 0
                self.reached = True
                self.success = False
            return result

        CuroboMotion.follow_trajectory = guarded_follow
    def apply(self,*args,**kwargs):
        action=args[0] if args else kwargs.get('control_actions',kwargs.get('action'))
        view=getattr(self,'_articulation_view',None)
        measured=to_numpy(view.get_joint_positions())[0].tolist()
        result=original_apply(self,*args,**kwargs)
        row={'sim_time':float(World.instance().current_time)}
        row['measured_joint_positions_before']=measured
        row['joint_names']=list(getattr(view,'dof_names',[]))
        for field in ('joint_indices','joint_positions','joint_velocities','joint_efforts'):
            value=getattr(action,field,None)
            row[field]=None if value is None else to_numpy(value).tolist()
        applied=self.get_applied_action()
        for field in ('joint_positions','joint_velocities','joint_efforts'):
            value=getattr(applied,field,None)
            row['applied_'+field]=None if value is None else to_numpy(value).tolist()
        kp,kd=view.get_gains()
        row['drive_stiffness']=to_numpy(kp).reshape(-1).tolist()
        row['drive_damping']=to_numpy(kd).reshape(-1).tolist()
        row['drive_max_efforts']=to_numpy(view.get_max_efforts()).reshape(-1).tolist()
        journal.write(json.dumps(row)+'\n')
        return result
    ArticulationController.apply_action=apply
    original_callback=CommandController.callback_physics
    def track_objects(self,*args,**kwargs):
        paths=getattr(self,'_project_track_paths',{})
        tcp_arm=getattr(self,'_project_track_tcp_arm',None)
        if paths or tcp_arm:
            poses={}
            for key,path in paths.items():
                p,q=self._get_object_pose(path);t=np.eye(4)
                t[:3,3]=to_numpy(p);t[:3,:3]=Rotation.from_quat(to_numpy(q)[[1,2,3,0]]).as_matrix();poses[key]=t.tolist()
            if tcp_arm:
                position,quaternion=self._get_ee_pose(tcp_arm=='right')
                tcp=np.eye(4)
                tcp[:3,3]=to_numpy(position)
                tcp[:3,:3]=Rotation.from_quat(to_numpy(quaternion)[[1,2,3,0]]).as_matrix()
                poses['tcp']=tcp.tolist()
            self._project_track_file.write(json.dumps({'sim_time':float(self.ui_builder.my_world.current_time),'poses':poses})+'\n')
        return original_callback(self,*args,**kwargs)
    CommandController.callback_physics=track_objects
    original_attach=CuroboMotion.attach_obj
    original_add=CuroboMotion.add_obstacle_from_prim_path
    def add_obstacle(self,prim_path,usd_path):
        stage=omni.usd.get_context().get_stage()
        if prim_path.startswith(balance_path) and balance_scene(stage):
            root=stage.GetPrimAtPath(prim_path)
            return sum(original_add(self,str(prim.GetPath()),None) for prim in Usd.PrimRange(root)
                       if prim.IsA(UsdGeom.Mesh) and planner_collider(prim)) if root else 0
        if not prim_path.startswith(('/World/background/','/World/Background/')):
            return original_add(self,prim_path,usd_path)
        saved=self.ignore_substring_list
        self.ignore_substring_list=[x for x in saved if x not in ['/World/background','/World/Background']]
        try:return original_add(self,prim_path,usd_path)
        finally:self.ignore_substring_list=saved
    CuroboMotion.add_obstacle_from_prim_path=add_obstacle
    original_obstacles=CuroboMotion.set_obstacles
    original_pose_update=CuroboMotion._update_obstacle_poses_fast
    def shared_mapping(self):return getattr(self.planner,'_project_attachments',{})
    def update_obstacle_poses(self):
        scene,updated=original_pose_update(self)
        return scene,updated or getattr(self,'_project_force_world_refresh',False)
    CuroboMotion._update_obstacle_poses_fast=update_obstacle_poses
    def obstacles(self, *, force=False):
        mapping=shared_mapping(self)
        self._project_attachments=mapping
        self.attached_objects=list(dict.fromkeys(p for paths in mapping.values() for p in paths))
        if not force:return original_obstacles(self)
        self._project_force_world_refresh=True
        try:return original_obstacles(self)
        finally:self._project_force_world_refresh=False
    CuroboMotion.set_obstacles=obstacles
    def detach(self):
        selected=getattr(self,'_project_detach_link',None)
        mapping=shared_mapping(self).copy()
        links=[selected] if selected else ['attached_object','left_attached_object']
        released={link:mapping[link] for link in links if link in mapping}
        if not released:return []
        restored=sorted({path for paths in released.values() for path in paths})
        remaining={link:paths for link,paths in mapping.items() if link not in released}
        # cuRobo's manager enables the exact world obstacles during detach.
        # Held geometry was omitted from the last world rebuild, so restore its
        # real current pose and collider names before the native manager looks them up.
        self.planner._project_attachments=remaining
        try:
            for path in restored:
                if path not in CuroboMotion.cached_obstacle_info:self.add_obstacle_from_prim_path(path,None)
            self.set_obstacles(force=True)
            world=set(self.planner.scene_collision_checker.get_obstacle_names(env_idx=0) or [])
            if not set(restored)<=world:raise RuntimeError('Missing native obstacles for planner detach: '+str(sorted(set(restored)-world)))
            for link,paths in released.items():
                for manager in self._attachment_managers():
                    manager.detach(link_name=link,enable_obstacle_names=paths)
        except Exception:
            self.planner._project_attachments=mapping
            self.set_obstacles(force=True)
            raise
        with (journal_path.parent/'planner-detachment-events.jsonl').open('a') as f:
            f.write(json.dumps({'removed_links':sorted(released),'restored_world_obstacles':restored,
                'remaining_attachments':remaining,'success':True})+'\n')
        return restored
    def attach(self,prim_paths,link_name='attached_object',ee_position=[0,0,0],ee_rotation=[1,0,0,0]):
        # Contact planning may exclude this mesh. Reintroduce its geometry for
        # the attachment manager to fit; the manager then disables its world
        # slot and carries it with the arm. No physical attachment is created.
        for path in prim_paths:
            if path not in CuroboMotion.cached_obstacle_info:self.add_obstacle_from_prim_path(path,None)
        self.set_obstacles()
        self._project_detach_link=link_name
        try:success=original_attach(self,prim_paths,link_name,ee_position,ee_rotation)
        finally:self._project_detach_link=None
        # The native attach only appends names whose meshes are in its world.
        # Unregistered render meshes must stay outside the active link mapping.
        attached_paths=[path for path in prim_paths if success and path in self.attached_objects]
        success=bool(success and attached_paths)
        if success:
            mapping=shared_mapping(self)
            mapping[link_name]=attached_paths;self._project_attachments=mapping
            self.planner._project_attachments=mapping
            self.attached_objects=list(dict.fromkeys(p for paths in mapping.values() for p in paths))
        with (journal_path.parent/'planner-attachment-events.jsonl').open('a') as f:
            f.write(json.dumps({'link':link_name,'paths':attached_paths,'requested_paths':list(prim_paths),'success':success})+'\n')
        return success
    CuroboMotion.detach_obj=detach
    CuroboMotion.attach_obj=attach
    old_command=CommandController.handle_command_any
    def command(self):
        nonlocal transport
        global _controller
        _controller=self
        cfg=self.data['command_config'];name=cfg.get('command')
        if name in ('ProjectXprPreflight', 'ProjectXprExecute', 'ProjectXprApproach'):
            if not balance_scene(omni.usd.get_context().get_stage()):
                raise ValueError('XPR trajectory query without a balance scene')
            from xpr_path_planner import approach, checked_release, dispatch, plan
            if name=='ProjectXprApproach':
                approach(self,cfg)
            elif name=='ProjectXprExecute':
                dispatch(self,cfg)
            else:
                if cfg.get('cache_release') and checked_release(self,cfg['phases'][0]) is not None:
                    self.data_to_send={'success':True,'retained_release_branch':True}
                    return
                result=plan(self,cfg['phases'],forecast=cfg.get('forecast',False))
                if cfg.get('cache_release') and result['success']:
                    release=cfg['phases'][0]
                    from xpr_path_planner import remember_release
                    remember_release(self,result,release,result['start'])
                if cfg.get('cache_carry'):
                    self._project_xpr_carry=result if result['success'] else None
                self.data_to_send={k:v for k,v in result.items() if k not in {'motion','start','phases','names'}}
                if result['success'] and 'approach_medicine_vial' in result['phases']:
                    self.data_to_send['approach_goal']=dict(zip(
                        result['names'],result['phases']['approach_medicine_vial'][-1].tolist()))
            return
        if name=='ProjectXprFingerDrive':
            from isaacsim.core.utils.types import ArticulationAction
            from sim_backend import physics

            if not balance_scene(omni.usd.get_context().get_stage()):
                raise ValueError('XPR drive request without a balance scene')
            robot=self._init_grippers()
            names=physics.get_dof_names(robot)
            actuator=self.gripper_R._joint_control_prim.rsplit('/',1)[-1]
            indices=np.asarray([names.index(actuator)])
            view=robot._articulation_view
            if cfg['mode']=='save':
                self._project_xpr_finger_drive=tuple(
                    to_numpy(a).reshape(-1)[indices].copy()
                    for a in (*view.get_gains(),view.get_max_efforts()))
            elif cfg['mode']=='restore':
                stiffness,damping,effort=self._project_xpr_finger_drive
                current=to_numpy(physics.get_joint_positions(robot,as_torch=False)).reshape(-1)[indices]
                physics.apply_action(robot,ArticulationAction(
                    joint_positions=current,joint_velocities=np.zeros(1),joint_indices=indices))
                physics.set_gains(robot,kps=stiffness,kds=damping,joint_indices=indices)
                physics.set_max_efforts(robot,effort,joint_indices=indices)
            else:
                raise ValueError('Unknown XPR drive operation')
            actual=[float(to_numpy(a).reshape(-1)[indices][0])
                    for a in (*view.get_gains(),view.get_max_efforts())]
            expected=[float(a[0]) for a in self._project_xpr_finger_drive]
            self.data_to_send={'success':bool(np.allclose(actual,expected)),
                               'actuator':actuator,'mode':cfg['mode'],
                               'stiffness':actual[0],'damping':actual[1],'max_effort_Nm':actual[2]}
            return
        if name=='ProjectBalancePanLoad':
            vial=cfg.get('vial','');pan=cfg.get('pan','')
            if vial!='/World/Objects/medicine_vial/entity' or pan!='/World/Objects/balance/entity/Pan':
                raise ValueError('Unexpected balance load prim')
            try:
                view=getattr(self,'_project_balance_contact_view',None)
                if view is None:
                    view=World.instance().physics_sim_view.create_rigid_contact_view(vial,filter_patterns=[pan])
                    self._project_balance_contact_view=view
                dt=float(World.instance().get_physics_dt())
                forces=to_numpy(view.get_contact_force_matrix(dt=dt))
                mass=float(forces.reshape(-1,3)[:,2].sum()*1000.0/9.81)
                self.data_to_send={'success':bool(np.isfinite(mass)),'mass_g':abs(mass)}
            except (AttributeError,RuntimeError,ValueError) as exc:
                self.data_to_send={'success':False,'error':str(exc)}
            return
        if name=='ProjectTransportClearance':
            if not guard_local:
                raise RuntimeError('Native transport clearance guard is unavailable')
            if cfg.get('enabled') is False:
                transport=None
                self.data_to_send={'success': True, 'enabled': False}
                return
            request={key: np.asarray(cfg[key], dtype=float) for key in (
                'live_tool_world','fixture_world','payload_in_tool','payload_bounds','fixture_bounds')}
            for key, value in request.items():
                expected_shape=(2,3) if key.endswith('_bounds') else (4,4)
                if value.shape!=expected_shape or not np.isfinite(value).all():
                    raise ValueError('Invalid transport clearance geometry: '+key)
            if any((request[key][1] <= request[key][0]).any() for key in ('payload_bounds','fixture_bounds')):
                raise ValueError('Transport clearance bounding boxes must have positive volume')
            margin=float(cfg['margin_m'])
            if cfg['arm'] not in ('left','right') or not 0. <= margin <= .01:
                raise ValueError('Invalid transport clearance arm or margin')
            world_from_robot=np.eye(4)
            world_from_robot[:3,3]=to_numpy(self.robot_init_position)
            wxyz=to_numpy(self.robot_init_rotation)
            world_from_robot[:3,:3]=Rotation.from_quat(wxyz[[1,2,3,0]]).as_matrix()
            transport={**request, 'arm': cfg['arm'], 'margin_m': margin, 'world_from_robot': world_from_robot,
                       'fixture_from_robot': np.linalg.inv(request['fixture_world']) @ world_from_robot}
            self.data_to_send={'success': True, 'enabled': True}
            return
        if name=='ProjectProbeSupport':
            from omni.physx import get_physx_scene_query_interface
            support=cfg['path']
            lo,hi=np.asarray(cfg['bounds_xy_m'],dtype=float)
            expected=float(cfg['height_m'])
            if (not support.startswith('/World/') or not np.isfinite([lo,hi]).all() or
                    not np.isfinite(expected) or np.any(hi<=lo)):
                raise ValueError('Invalid support probe geometry')
            query=get_physx_scene_query_interface()
            hits=[]
            for u,v in product((.17,.5,.83),repeat=2):
                x,y=lo+(hi-lo)*[u,v]
                hit=probe_support_ray(query,(float(x),float(y),expected+.20),support)
                if hit is not None:
                    hits.append(hit)
            self.data_to_send={'support':support,'expected_height_m':expected,'hits':hits};return
        if name=='ProjectGripperConfiguration':
            self._init_grippers();contracts={}
            for side,gripper in [('left',self.gripper_L),('right',self.gripper_R)]:
                contracts[side]={'joint_names':list(gripper._joint_prim_names),
                    'opened_positions':np.asarray(gripper.joint_opened_positions).tolist(),
                    'closed_positions':np.asarray(gripper.joint_closed_positions).tolist(),
                    'actuator':gripper._joint_control_prim.rsplit('/',1)[-1],
                    'type':gripper.gripper_type}
            self.data_to_send={'success':True,'grippers':contracts};return
        if name == 'ProjectGripUnload':
            from isaacsim.core.utils.types import ArticulationAction
            from sim_backend import physics

            arm = cfg['arm']
            fraction = float(cfg['effort_fraction'])
            if arm not in ('left', 'right') or not 0. < fraction <= 1.:
                raise ValueError('Invalid grip unloading command')
            robot = self._init_grippers()
            view = robot._articulation_view
            gripper = self.gripper_R if arm == 'right' else self.gripper_L
            if fraction == 1.:
                actuator = gripper._joint_control_prim.rsplit('/', 1)[-1]
                names = physics.get_dof_names(robot)
                index = names.index(actuator)
                finger = gripper._joint_prim_names.index(actuator)
                positions = to_numpy(physics.get_joint_positions(robot, as_torch=False)).reshape(-1)
                gains = [float(to_numpy(g).reshape(-1)[index]) for g in view.get_gains()]
                effort = float(to_numpy(view.get_max_efforts()).reshape(-1)[index])
                velocity = float(gripper._joint_closed_velocities[finger])
                gap = float(gripper.joint_opened_positions[finger] - positions[index])
                if gains[0] != 0. or gains[1] <= 0. or not np.isfinite(effort) or effort <= 0. or not velocity * gap < 0.:
                    raise ValueError('Unload requires an active native closing velocity drive')
                self._project_unload = {'arm': arm, 'index': index, 'actuator': actuator,
                                        'effort': effort, 'velocity': velocity, 'last_fraction': 1.}
            unload = self._project_unload
            if unload['arm'] != arm or fraction > unload['last_fraction']:
                raise ValueError('Unload must continue on the same actuator and decrease effort')
            index = unload['index']
            indices = np.asarray([index])
            target_effort = unload['effort'] * fraction
            if fraction < 1.:
                physics.set_max_efforts(robot, np.asarray([target_effort]), joint_indices=indices)
                position = to_numpy(physics.get_joint_positions(robot, as_torch=False)).reshape(-1)[index]
                physics.apply_action(robot, ArticulationAction(
                    joint_positions=np.asarray([position]),
                    joint_velocities=np.asarray([unload['velocity']]), joint_indices=indices))
            unload['last_fraction'] = fraction
            actual_effort = float(to_numpy(view.get_max_efforts()).reshape(-1)[index])
            self.data_to_send = {'success': bool(np.isclose(actual_effort, target_effort, atol=.0001)),
                                 'sim_time_s': float(World.instance().current_time),
                                 'actuator': unload['actuator'], 'closing_velocity_rad_s': unload['velocity'],
                                 'max_effort_Nm': actual_effort}
            return
        if name=='ProjectPrepareFingerRelease':
            from sim_backend import physics
            self.robot=self._init_grippers();side=cfg['arm']
            if side not in ['left','right']:raise ValueError('Invalid arm')
            gripper=self.gripper_R if side=='right' else self.gripper_L
            ids=np.asarray(gripper._joint_dof_indicies[:2],dtype=int)
            current=to_numpy(physics.get_joint_positions(self.robot,as_torch=False)).reshape(-1)[ids]
            lo,hi=physics.get_dof_limits(self.robot,as_torch=False)
            target=np.clip(np.asarray(gripper.joint_opened_positions[:2],dtype=float),to_numpy(lo)[ids],to_numpy(hi)[ids])
            kp,kd=self.robot._articulation_view.get_gains()
            original={'stiffness':to_numpy(kp).reshape(-1)[ids].tolist(),'damping':to_numpy(kd).reshape(-1)[ids].tolist()}
            hold_command=None
            if side=='right':
                from isaacsim.core.utils.types import ArticulationAction
                velocity=np.zeros_like(current)
                # Clear the old close targets while the existing gains are in
                # effect. The next physics step uses both new position drives.
                physics.apply_action(self.robot,ArticulationAction(
                    joint_positions=current.copy(),joint_velocities=velocity,joint_indices=ids))
                hold_command={'position_rad':current.tolist(),'velocity_rad_s':velocity.tolist(),
                              'joint_indices':ids.tolist()}
            physics.set_gains(self.robot,kps=np.full(2,100.),kds=np.full(2,5.),joint_indices=ids)
            physics.set_max_efforts(self.robot,np.full(2,5.),joint_indices=ids)
            self._project_finger_release={'arm':side,'indices':ids,'initial':current.copy(),'target':target,'fraction':0.}
            self.data_to_send={'success':True,'arm':side,'initial_rad':current.tolist(),'target_rad':target.tolist(),
                'original_gains':original,'hold_command_before_gain_switch':hold_command,
                'release_gains':{'stiffness':100.,'damping':5.,'max_effort_Nm':5.}}
            return
        if name=='ProjectFingerReleaseTarget':
            from sim_backend import physics
            from isaacsim.core.utils.types import ArticulationAction
            session=self._project_finger_release;fraction=float(cfg['fraction'])
            if not session['fraction']<=fraction<=1.:raise ValueError('Opening must advance monotonically')
            target=session['initial']+fraction*(session['target']-session['initial'])
            physics.apply_action(self.robot,ArticulationAction(joint_positions=target,joint_velocities=np.zeros(2),joint_indices=session['indices']))
            session['fraction']=fraction
            current=to_numpy(physics.get_joint_positions(self.robot,as_torch=False)).reshape(-1)[session['indices']]
            self.data_to_send={'success':True,'fraction':fraction,'actual_rad':current.tolist(),'target_rad':target.tolist()}
            return
        if name=='ProjectTrackObjects':
            paths=cfg.get('paths',{})
            tcp_arm=cfg.get('tcp_arm')
            if not isinstance(paths,dict) or any(not isinstance(path,str) or not path.startswith('/World/Objects/')
                                                  for path in paths.values()):
                raise ValueError('Track outside task objects')
            if tcp_arm not in (None,'left','right') or tcp_arm and 'tcp' in paths:
                raise ValueError('Invalid TCP tracking arm or key')
            self._project_track_paths=paths
            self._project_track_tcp_arm=tcp_arm
            if not hasattr(self,'_project_track_file'):
                self._project_track_file=(journal_path.parent/'object-physics-120hz.jsonl').open('a',buffering=1)
            self.data_to_send={'success':True,'tracked':list(paths)+(['tcp'] if tcp_arm else [])};return
        if name=='ProjectCentrifugeRotorDrive':
            root=cfg.get('root');joint_path=cfg.get('joint');action=cfg.get('action')
            expected='/World/Objects/centrifuge/entity'
            if root!=expected or joint_path!=expected+'/rotor_joint':
                raise ValueError('Centrifuge rotor drive is bound to the task centrifuge rotor joint')
            if action not in ('drive','stop','hold','status'):
                raise ValueError('Unknown centrifuge rotor drive action')
            stage=omni.usd.get_context().get_stage()
            joint=stage.GetPrimAtPath(joint_path)
            if not joint or not joint.IsA(UsdPhysics.RevoluteJoint):
                raise ValueError('Centrifuge rotor joint is not a revolute joint')
            rotor_path=root+'/rotor'
            joint_api=UsdPhysics.RevoluteJoint(joint)
            body0=[str(target) for target in joint_api.GetBody0Rel().GetTargets()]
            body1=[str(target) for target in joint_api.GetBody1Rel().GetTargets()]
            axis=str(joint_api.GetAxisAttr().Get())
            if body0!=[root] or body1!=[rotor_path] or axis!='Z':
                raise ValueError('Centrifuge rotor joint does not match the task binding')

            def bounded(key, default, lower, upper):
                value=cfg.get(key,default)
                if (not isinstance(value,(int,float)) or isinstance(value,bool)
                        or not np.isfinite(value)):
                    raise ValueError('Invalid centrifuge rotor drive '+key)
                value=float(value)
                if not lower<=value<=upper:
                    raise ValueError('Centrifuge rotor drive '+key+' is outside its fixed range')
                return value

            stiffness=0.;damping=0.;max_force=0.;target_velocity=0.;target_angle=None
            hold_mode=None
            # UsdPhysics angular drive targets use degrees (position) and
            # degrees/second (velocity), the same convention as joint limits.
            if action=='drive':
                velocity=cfg.get('velocity_deg_s')
                if (not isinstance(velocity,(int,float)) or isinstance(velocity,bool)
                        or not np.isfinite(velocity) or not 0.<velocity<=180.):
                    raise ValueError('Centrifuge rotor drive needs a fixed forward velocity')
                damping=bounded('damping',.8,.05,5.)
                max_force=bounded('max_force_nm',2.,.05,5.)
                target_velocity=float(velocity)
            elif action=='stop':
                damping=bounded('damping',.8,.05,5.)
                max_force=bounded('max_force_nm',2.,.05,5.)
            elif action=='hold':
                # The native joint observation wraps at +-180 deg, so a
                # stiffness position target cannot be authored safely after
                # an accumulated rotation.  Hold is a zero-velocity brake.
                hold_mode='zero_velocity_brake'
                damping=bounded('damping',.8,.05,5.)
                max_force=bounded('max_force_nm',2.,.05,5.)

            def pose(path):
                position,quaternion=self._get_object_pose(path)
                matrix=np.eye(4)
                matrix[:3,3]=to_numpy(position)
                matrix[:3,:3]=Rotation.from_quat(to_numpy(quaternion)[[1,2,3,0]]).as_matrix()
                return matrix

            try:
                sim_time=float(self.get_current_simulation_time())
                angle=centrifuge_relative_angle_deg(pose(root),pose(rotor_path))
                if action=='status':
                    actual={}
                    if joint.HasAPI(UsdPhysics.DriveAPI,'angular'):
                        drive=UsdPhysics.DriveAPI(joint,'angular')
                        for key,getter in (
                                ('stiffness',drive.GetStiffnessAttr),
                                ('damping',drive.GetDampingAttr),
                                ('max_force_nm',drive.GetMaxForceAttr),
                                ('target_velocity_deg_s',drive.GetTargetVelocityAttr),
                                ('target_position_deg',drive.GetTargetPositionAttr)):
                            attr=getter()
                            value=None if attr is None else attr.Get()
                            actual[key]=None if value is None else float(value)
                        type_attr=drive.GetTypeAttr()
                        actual['type']=None if type_attr is None or type_attr.Get() is None else str(type_attr.Get())
                    self.data_to_send={'success':True,'action':'status','root':root,
                        'joint':joint_path,'sim_time_s':sim_time,'rotor_angle_deg':angle,
                        'drive':actual,'physical_key_pressed':False}
                    return
                if target_angle is None:
                    target_angle=angle
                drive=UsdPhysics.DriveAPI.Apply(joint,'angular')
                drive.CreateTypeAttr().Set('force')
                drive.CreateStiffnessAttr().Set(stiffness)
                drive.CreateDampingAttr().Set(damping)
                drive.CreateMaxForceAttr().Set(max_force)
                drive.CreateTargetVelocityAttr().Set(target_velocity)
                drive.CreateTargetPositionAttr().Set(float(target_angle))
                actual={
                    'type':str(drive.GetTypeAttr().Get()),
                    'stiffness':float(drive.GetStiffnessAttr().Get()),
                    'damping':float(drive.GetDampingAttr().Get()),
                    'max_force_nm':float(drive.GetMaxForceAttr().Get()),
                    'target_velocity_deg_s':float(drive.GetTargetVelocityAttr().Get()),
                    'target_position_deg':float(drive.GetTargetPositionAttr().Get()),
                    'hold_mode':hold_mode,
                }
                expected={'type':'force','stiffness':stiffness,'damping':damping,
                          'max_force_nm':max_force,'target_velocity_deg_s':float(target_velocity),
                          'target_position_deg':float(target_angle)}
                success=all(actual[key]==value if key=='type' else np.isclose(actual[key],value,atol=1e-6)
                            for key,value in expected.items())
                session=dict(getattr(self,'_project_centrifuge_rotor',{}) or {})
                session.update({'mode':action,'sim_time_s':sim_time,'angle_deg':angle,
                                'target_velocity_deg_s':actual['target_velocity_deg_s'],
                                'target_position_deg':actual['target_position_deg'],
                                'hold_mode':hold_mode,'joint':joint_path})
                if action=='drive':
                    session['drive_start_sim_time_s']=sim_time
                    session['drive_start_angle_deg']=angle
                elif action=='stop':
                    session['stop_sim_time_s']=sim_time
                    session['stop_angle_deg']=angle
                self._project_centrifuge_rotor=session
                row={'sim_time_s':sim_time,'action':action,'root':root,'joint':joint_path,
                     'angle_deg':angle,'drive':actual,'success':bool(success),
                     'hold_mode':hold_mode,'physical_key_pressed':False}
                with (journal_path.parent/'centrifuge-rotor-commands.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                self.data_to_send={'success':bool(success),'action':action,'root':root,
                    'joint':joint_path,'sim_time_s':sim_time,'rotor_angle_deg':angle,
                    'drive':actual,'expected':expected,'hold_mode':hold_mode,
                    'physical_key_pressed':False,'start_input':None if action=='status' else
                    'controlled_simulation_command'}
            except Exception as exc:
                self.data_to_send={'success':False,'action':action,'root':root,
                    'joint':joint_path,'error':repr(exc)}
            return
        if name=='ProjectGripperCollisionBounds':
            side={'left':'l','right':'r'}[cfg['arm']]
            stage=omni.usd.get_context().get_stage()
            xforms=UsdGeom.XformCache()
            bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
            shapes=[]
            for link in stage.GetPrimAtPath('/G2').GetChildren():
                if not link.GetName().startswith('gripper_'+side+'_'):continue
                colliders=[prim for prim in Usd.PrimRange(link,Usd.TraverseInstanceProxies())
                           if prim.IsA(UsdGeom.Boundable) and prim.HasAPI(UsdPhysics.CollisionAPI)
                           and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False]
                if not colliders:continue
                authored_link=np.asarray(xforms.GetLocalToWorldTransform(link)).T
                p,q=self._get_object_pose(str(link.GetPath()))
                live_link=np.eye(4);live_link[:3,3]=to_numpy(p)
                live_link[:3,:3]=Rotation.from_quat(to_numpy(q)[[1,2,3,0]]).as_matrix()
                for prim in colliders:
                    extents=bounds.ComputeUntransformedBound(prim).ComputeAlignedRange()
                    if extents.IsEmpty():raise RuntimeError('Enabled gripper collider has no bounds: '+str(prim.GetPath()))
                    mount=np.linalg.inv(authored_link)@np.asarray(xforms.GetLocalToWorldTransform(prim)).T
                    world=live_link@mount
                    points=np.asarray(list(product(*zip(extents.GetMin(),extents.GetMax()))))
                    corners=points@world[:3,:3].T+world[:3,3]
                    shapes.append({'path':str(prim.GetPath()),'corners_world_m':corners.tolist()})
            self.data_to_send={'success':bool(shapes),'shapes':shapes,'sim_time':float(self.ui_builder.my_world.current_time)};return
        if name=='ProjectKinematicSnapshot':
            from sim_backend import physics
            names=physics.get_dof_names(self.ui_builder.articulation)
            joints=to_numpy(physics.get_joint_positions(self.ui_builder.articulation,as_torch=False)).reshape(-1)
            lo,hi=physics.get_dof_limits(self.ui_builder.articulation,as_torch=False)
            limits=np.stack([to_numpy(lo),to_numpy(hi)],axis=-1)
            links={};usd_links={}
            cache=UsdGeom.XformCache()
            stage=omni.usd.get_context().get_stage()
            for side in ['l','r']:
                for suffix in ['arm_'+side+'_end_link','gripper_'+side+'_base_link',
                    *['gripper_'+side+'_'+part+'_link'+str(n) for part in ['inner','outer','support'] for n in [1,2]]]:
                    p,q=self._get_object_pose('/G2/'+suffix)
                    links[suffix]={'position':to_numpy(p).tolist(),'quaternion_wxyz':to_numpy(q).tolist()}
                    usd_links[suffix]=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/G2/'+suffix))).T.tolist()
            self.data_to_send={'success':True,'joint_names':names,'joint_positions':joints.tolist(),
                'native_limits':limits.tolist(),'native_limits_layout':'joint_min_max','links':links,'usd_links':usd_links,'robot_base_position':to_numpy(self.robot_init_position).tolist(),
                'robot_base_quaternion_wxyz':to_numpy(self.robot_init_rotation).tolist()}
            kp,kd=self.ui_builder.articulation._articulation_view.get_gains()
            self.data_to_send['drive_stiffness']=to_numpy(kp).tolist()
            self.data_to_send['drive_damping']=to_numpy(kd).tolist()
            return
        if name=='ProjectSnapshot':
            stage=omni.usd.get_context().get_stage();attributes={}
            for path in cfg.get('joint_paths',[]):
                if not path.startswith('/World/Objects/'):raise ValueError('Diagnostic path outside task objects')
                prim=stage.GetPrimAtPath(path)
                attr=prim.GetAttribute('physics:jointEnabled') if prim else None
                attributes[path]=bool(attr.Get()) if attr else False
            mappings={}
            obstacles=set()
            for motion in self.ui_builder.curoboMotion.values():
                mappings.update(shared_mapping(motion));motion.set_obstacles()
                obstacles.update(motion.planner.scene_collision_checker.get_obstacle_names(env_idx=0) or [])
            self.data_to_send={'success':True,'attach_states':self.attach_states.copy(),'planner_attachments':mappings,
                'planner_obstacles':sorted(obstacles),'joint_enabled':attributes,'sim_time':self.get_current_simulation_time()}
            return
        if name=='ProjectDetachPlannerArm':
            right=cfg['arm']=='right';link='attached_object' if right else 'left_attached_object'
            seen=set();restored=set();remaining={}
            for motion in self.ui_builder.curoboMotion.values():
                if id(motion) in seen:continue
                seen.add(id(motion));motion._project_detach_link=link
                try:restored.update(motion.detach_obj())
                finally:motion._project_detach_link=None
                remaining.update(shared_mapping(motion))
            self.attach_states={p:r for p,r in self.attach_states.items() if r!=right}
            self.data_to_send={'success':True,'attach_states':self.attach_states.copy(),
                'restored_world_obstacles':sorted(restored),'planner_attachments':remaining};return
        return old_command(self)
    CommandController.handle_command_any=command
    original_restore=CommandController.restore_state
    def restore(self,state):
        if self.playback_waited_frame_num==0 and state and not state.get('attach_states') and self.attach_states:
            self.ui_builder.detach_objs();self.attach_states={}
        return original_restore(self,state)
    CommandController.restore_state=restore

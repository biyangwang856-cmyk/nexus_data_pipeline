"""Trusted contract for the HERMLE Z 32 HK centrifuge tube cycle.

The accepted cycle is::

    open lid -> load tube_0 into the specified rotor slot -> close lid ->
    issue the controlled start command -> wait -> stop and verify the rotor
    settled -> reopen lid -> return the same tube_0 to its rack slot

Only ``tube_0`` is the task workpiece, and each placement is measured against
the target resolved from the live instrument/rack geometry
(``rotor_slot_front`` / ``rack_slot_front``).

The intermediate relation ``tube_in_rotor_slot`` is a load check.  It is never
final acceptance.  Final acceptance requires, in order and with simulation
times, a measured load, a measured lid close, an acknowledged controlled start
command with measured initial rotor rotation, a requested wait duration,
positive rotor-joint rotation, a measured stop whose trailing samples are
stationary, a measured lid reopen, and a measured return of the specified tube.
A start command or an elapsed wait is never treated as proof that the rotor
ran, and the lid may not reopen until measured rotor motion has stopped.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

RELATION = 'tube_in_rotor_slot'
ROTOR_TARGET = 'rotor_slot_front'
RACK_TARGET = 'rack_slot_front'
CENTRIFUGE = 'centrifuge'
RACK = 'rack'
TUBE = 'tube_0'

FACT_OPEN = 'centrifuge:open'
FACT_CLOSED = 'centrifuge:closed'
FACT_CYCLED = 'centrifuge:cycled'
FACT_REOPENED = 'centrifuge:reopened'
FACT_LOADED = 'centrifuge:loaded'
FACT_START = 'centrifuge:start_pressed'
FACT_WAITED = 'centrifuge:run_complete'
FACT_STOPPED = 'centrifuge:stopped'
FACT_RAN = 'centrifuge:ran'
FACT_RETURNED = 'centrifuge:returned'

# Local frames (metres) taken from install_centrifuge_assets.py.  These are the
# legacy fallbacks; newer scenes may record measured values in their
# ``centrifuge`` metadata block (see ``rotor_center_local`` and friends).
ROTOR_LOCAL = np.array([0.0, 0.190, 0.260])
# Authored target, kept as the single runtime/audit reference.  Measured
# against the current asset it is 28.5 mm from the nearest well centre and
# 20 mm below the well floor, and the wells have no collision geometry; the
# load gate therefore reports a real gap until the well target/physics exists.
ROTOR_WELL_LOCAL = np.array([0.0, 0.135, 0.225])
RACK_SLOT_LOCAL = np.array([-0.06, -0.0225, 0.01])   # front-left slot on the rack
# Depth of the authored well below the rotor centre, used only when a scene
# supplies rotor_center_local_m and slot_radius_m but no explicit slot vector.
ROTOR_WELL_DROP_M = 0.035

# Acceptance tolerances.  These describe measurement categories, not physics.
PLACEMENT_HORIZONTAL_M = 0.012
PLACEMENT_VERTICAL_M = 0.012
PLACEMENT_TILT_RAD = np.deg2rad(9.0)
LID_CLOSED_MAX_DEG = 5.0
LID_OPEN_DEG = 65.0          # legacy authored lid opening angle
LID_OPEN_MAX_DEG = -55.0      # legacy: -(LID_OPEN_DEG - 10 deg tolerance)
# The start key has no physical press interface in the current asset.  The
# accepted start input is the controlled simulation command, and its success is
# measured by the rotor actually turning.
START_INPUT = 'controlled_simulation_command'
ROTOR_DRIVE_VELOCITY_DEG_S = 90.0
ROTOR_DRIVE_DAMPING = 0.8
ROTOR_DRIVE_MAX_FORCE_NM = 2.0
# Stop and hold are deliberately velocity brakes.  The native joint observation
# wraps at +-180 deg, so authoring a stiffness-driven position target after an
# accumulated rotation would command the rotor to a wrong absolute angle.
ROTOR_HOLD_MODE = 'zero_velocity_brake'
ROTOR_HOLD_DAMPING = 0.8
ROTOR_HOLD_MAX_FORCE_NM = 2.0
ROTOR_START_MIN_DEG = 5.0
ROTOR_STOP_WINDOW_S = 0.4
ROTOR_STOP_MAX_SPEED_DEG_S = 1.0
ROTOR_STOP_MAX_SPAN_DEG = 1.5
ROTOR_STOP_SETTLE_TIMEOUT_S = 5.0
ROTOR_OPEN_CHECK_WINDOW_S = 0.5
ROTOR_RUN_MIN_DEG = 20.0
ROTOR_CAPTURE_RADIUS_M = 0.095
ROTOR_CAPTURE_Z_MIN_M = -0.115
ROTOR_CAPTURE_Z_MAX_M = 0.120
SETTLE_MAX_M = 0.003
OTHER_TUBE_MAX_M = 0.010
TUBE_MUST_MOVE_MIN_M = 0.050
MIN_LOAD_FRAMES = 3
TAIL_FRAMES = 20
# Legacy fallback only: the runtime converts requested seconds with the server's
# reported ``GetPhysicsDt`` (client.get_physics_dt()); this value is used when
# that query is unavailable.  It matches the default Isaac World physics rate.
ROBOT_STEPS_PER_SECOND = 60.0


def bind(scene, robot_id):
    centrifuge_meta = scene.get("centrifuge", {}) if isinstance(scene, dict) else {}
    if isinstance(centrifuge_meta, dict) and "close_lid_at_end" in centrifuge_meta:
        close_at_end = bool(centrifuge_meta["close_lid_at_end"])
    else:
        close_at_end = robot_id == "g2crsb_o6_v2"
    end_clause = (
        "close the lid again (close_centrifuge_lid), and finish with verify_task."
        if close_at_end else
        "and finish with verify_task."
    )
    return {
        "role_bindings": {"operator": "right"},
        "manipulated_objects": [TUBE],
        "grasp_profiles": {TUBE: ["topdown_box"]},
        "targets": [ROTOR_TARGET, RACK_TARGET],
        "target_objects": {ROTOR_TARGET: TUBE, RACK_TARGET: TUBE},
        "skill_targets": {"move_held": [ROTOR_TARGET, RACK_TARGET]},
        "release_modes": {TUBE: "gentle"},
        "relations": [RELATION],
        "bindings": {"workpiece": TUBE, "receiver": CENTRIFUGE},
        "tube_objects": ["tube_0", "tube_1", "tube_2"],
        "centrifuge": centrifuge_meta if isinstance(centrifuge_meta, dict) else {},
        "close_lid_at_end": close_at_end,
        "required_capabilities": ["friction_grasp", "held_object_motion",
                                  "gripper_opening_control", "curobo"],
        "reference_strategy": (
            f"Open the {CENTRIFUGE} lid, grasp only {TUBE} with topdown_box as operator, move it to "
            f"{ROTOR_TARGET}, release gently, and let the contract measure it in that rotor slot. "
            f"If the load is not yet measured, verify_relation {RELATION} for {TUBE}; this is an "
            "intermediate load check and never satisfies final acceptance. Then close the lid, issue "
            "the controlled start command (the key has no physical press interface), run "
            "wait_centrifuge for the requested time; it stops the rotor and verifies a stationary "
            "window before the lid may be reopened. Then reopen the lid, move the same tube to "
            f"{RACK_TARGET}, release gently, {end_clause} During recovery, resume "
            "from measured facts: omit the lid open/close and load only when they are already "
            "achieved, but never claim that the rotor ran or stopped. Final acceptance needs "
            "recorded rotor rotation after the start command and measured stationary samples after "
            "the stop command and before the lid is reopened."
        ),
    }


def close_lid_at_end(spec=None):
    """Whether final verification requires closing the lid after returning the tube."""
    meta = _metadata(spec)
    if "close_lid_at_end" in meta:
        return bool(meta["close_lid_at_end"])
    return bool(isinstance(spec, dict) and spec.get("close_lid_at_end"))


def _metadata(spec):
    """The scene's ``centrifuge`` block, when it is a dict."""
    meta = (spec or {}).get("centrifuge") if isinstance(spec, dict) else None
    return meta if isinstance(meta, dict) else {}


def _vector3(value, fallback):
    try:
        array = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        array = np.zeros(0)
    if array.size != 3 or not np.isfinite(array).all():
        return np.array(fallback, dtype=float)
    return array


def rotor_center_local(spec=None):
    """Rotor axis origin in the centrifuge frame (metadata, else legacy)."""
    return _vector3(_metadata(spec).get("rotor_center_local_m"), ROTOR_LOCAL)


def rotor_slot_local(spec=None):
    """Front rotor-slot target in the centrifuge frame.

    Priority: explicit ``rotor_slot_local_m``; measured centre plus
    ``slot_radius_m`` with the legacy well depth; the legacy authored vector.
    """
    meta = _metadata(spec)
    if meta.get("rotor_slot_local_m") is not None:
        return _vector3(meta.get("rotor_slot_local_m"), ROTOR_WELL_LOCAL)
    if meta.get("rotor_center_local_m") is not None and finite(meta.get("slot_radius_m")):
        return rotor_center_local(spec) + np.array(
            [0.0, -float(meta["slot_radius_m"]), -ROTOR_WELL_DROP_M])
    return np.array(ROTOR_WELL_LOCAL, dtype=float)


def rack_slot_local(spec=None):
    """Front rack slot in the rack frame (metadata, else legacy)."""
    return _vector3(_metadata(spec).get("rack_slot_local_m"), RACK_SLOT_LOCAL)


def lid_open_deg(spec=None):
    """Measured lid opening angle in degrees (metadata, else legacy)."""
    value = _metadata(spec).get("lid_open_deg")
    return float(value) if finite(value) else LID_OPEN_DEG


def lid_open_max_deg(spec=None):
    """Recorded lid angle that counts as open, with the legacy 10 degree slack."""
    return -(lid_open_deg(spec) - 10.0)


def slot_pose(receiver_pose, reference, spec=None):
    if reference == ROTOR_TARGET:
        local = rotor_slot_local(spec)
    elif reference == RACK_TARGET:
        local = rack_slot_local(spec)
    else:
        raise ValueError('Unknown centrifuge target ' + reference)
    pose = np.asarray(receiver_pose, dtype=float).copy()
    pose[:3, 3] = pose[:3, :3] @ local + pose[:3, 3]
    return pose


def resolve_target(geometry, reference, obj):
    if obj != TUBE:
        raise ValueError('Centrifuge targets are bound to ' + TUBE)
    if reference == ROTOR_TARGET:
        receiver = geometry.ops.pose(geometry.robot, CENTRIFUGE)
    elif reference == RACK_TARGET:
        receiver = geometry.ops.pose(geometry.robot, RACK)
    else:
        raise ValueError('Unknown centrifuge target ' + reference)
    pose = slot_pose(receiver, reference, getattr(geometry, 'spec', None))
    pose[:3, :3] = receiver[:3, :3] @ Rotation.from_euler('z', 0.0).as_matrix()
    return pose, []


def placement_error(actual, target):
    relative = np.linalg.inv(np.asarray(target, dtype=float)) @ np.asarray(actual, dtype=float)
    return {
        'horizontal_m': float(np.linalg.norm(relative[:2, 3])),
        'vertical_m': float(relative[2, 3]),
        'position_m': float(np.linalg.norm(relative[:3, 3])),
        'tilt_rad': float(np.arccos(np.clip(float(relative[2, 2]), -1.0, 1.0))),
    }


def placement_passed(errors):
    values = [errors['horizontal_m'], errors['vertical_m'], errors['tilt_rad']]
    return bool(np.isfinite(values).all()
                and errors['horizontal_m'] <= PLACEMENT_HORIZONTAL_M
                and abs(errors['vertical_m']) <= PLACEMENT_VERTICAL_M
                and errors['tilt_rad'] <= PLACEMENT_TILT_RAD)


def rotor_center(centrifuge_pose, spec=None):
    pose = np.asarray(centrifuge_pose, dtype=float)
    return pose[:3, :3] @ rotor_center_local(spec) + pose[:3, 3]


def in_rotor(actual, centrifuge_pose, spec=None):
    """Whether a tube origin lies in the rotor capture volume."""
    center = rotor_center(centrifuge_pose, spec)
    base = np.asarray(actual, dtype=float)[:3, 3]
    horizontal = float(np.linalg.norm((base - center)[:2]))
    vertical = float(base[2] - center[2])
    return bool(horizontal <= ROTOR_CAPTURE_RADIUS_M
                and ROTOR_CAPTURE_Z_MIN_M <= vertical <= ROTOR_CAPTURE_Z_MAX_M)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def rotor_motion(samples, start_angle_deg=None):
    """Rotation span from observable joint angles, unwrapped between samples.

    ``get_articulation_joint_info`` exposes ``current_angle_deg``; it carries no
    documented velocity channel.  Sampling at the physics step avoids most
    aliasing, and the raw samples are retained in the event for audit.
    """
    values = []
    if finite(start_angle_deg):
        values.append(float(start_angle_deg))
    for row in samples:
        value = row.get('rotor_angle_deg') if isinstance(row, dict) else None
        if finite(value):
            values.append(float(value))
    if len(values) < 2:
        return {'observable': False, 'observed_rotation_deg': None, 'passed': False,
                'samples_deg': values}
    unwrapped = [values[0]]
    for value in values[1:]:
        delta = (value - unwrapped[-1] + 180.0) % 360.0 - 180.0
        unwrapped.append(unwrapped[-1] + delta)
    span = float(max(unwrapped) - min(unwrapped))
    return {'observable': True, 'observed_rotation_deg': span,
            'passed': bool(span >= ROTOR_RUN_MIN_DEG),
            'samples_deg': values, 'unwrapped_deg': unwrapped}


def _sampled_angles(samples):
    """Return sorted ``(sim_time_s, unwrapped_angle_deg)`` from recorded samples.

    The joint observation wraps, so consecutive samples are unwrapped locally.
    Duplicate simulation timestamps are collapsed to their latest observation.
    """
    rows = []
    for row in samples or []:
        if not isinstance(row, dict):
            continue
        if finite(row.get('sim_time_s')) and finite(row.get('rotor_angle_deg')):
            rows.append((float(row['sim_time_s']), float(row['rotor_angle_deg'])))
    rows.sort(key=lambda row: row[0])
    unique = []
    for time_s, angle in rows:
        if unique and time_s <= unique[-1][0] + 1e-9:
            unique[-1] = (time_s, angle)
        else:
            unique.append((time_s, angle))
    times = [row[0] for row in unique]
    angles = [row[1] for row in unique]
    unwrapped = list(angles)
    for index in range(1, len(unwrapped)):
        delta = (unwrapped[index] - unwrapped[index - 1] + 180.0) % 360.0 - 180.0
        unwrapped[index] = unwrapped[index - 1] + delta
    return times, unwrapped


def rotor_window(samples):
    """Recompute a stationary window from measured rotor samples.

    A window is stationary only when it spans at least ``ROTOR_STOP_WINDOW_S``
    of simulation time and every observed interval stays below the fixed speed
    and total-span limits.  A boolean flag recorded by the caller is ignored.
    """
    times, angles = _sampled_angles(samples)
    if len(times) < 3:
        return {'observable': False, 'settled': False, 'sample_count': len(times),
                'window_s': None, 'span_deg': None, 'max_speed_deg_s': None}
    speeds = []
    for (time0, angle0), (time1, angle1) in zip(zip(times, angles), zip(times[1:], angles[1:])):
        delta_t = time1 - time0
        if delta_t >= 1.0 / 240.0:
            speeds.append(abs(angle1 - angle0) / delta_t)
    window_s = float(times[-1] - times[0])
    span = float(max(angles) - min(angles))
    max_speed = float(max(speeds)) if speeds else None
    settled = bool(window_s >= ROTOR_STOP_WINDOW_S - 1e-6
                   and finite(max_speed) and max_speed <= ROTOR_STOP_MAX_SPEED_DEG_S
                   and span <= ROTOR_STOP_MAX_SPAN_DEG)
    return {'observable': True, 'settled': settled, 'sample_count': len(times),
            'window_s': window_s, 'span_deg': span, 'max_speed_deg_s': max_speed}


def start_evidence(event):
    """Recompute the start input and its first measured rotor rotation."""
    if not isinstance(event, dict):
        return {'passed': False, 'observable': False, 'sample_count': 0,
                'observed_rotation_deg': None, 'reason': 'missing_start_event'}
    times, angles = _sampled_angles(event.get('start_samples'))
    observed = float(max(angles) - min(angles)) if len(angles) >= 2 else None
    lid = event.get('lid_angle_deg')
    command_ok = event.get('command_success') is True
    input_ok = (event.get('start_input') == START_INPUT
                and event.get('physical_button_pressed') is not True)
    lid_ok = bool(finite(lid) and abs(float(lid)) <= LID_CLOSED_MAX_DEG)
    observable = bool(len(times) >= 2 and finite(observed))
    passed = bool(command_ok and input_ok and lid_ok and observable
                  and float(observed) >= ROTOR_START_MIN_DEG)
    return {'passed': passed, 'observable': observable, 'sample_count': len(times),
            'observed_rotation_deg': observed, 'command_success': command_ok,
            'physical_button_pressed': event.get('physical_button_pressed'),
            'start_input': event.get('start_input'), 'lid_angle_deg': lid,
            'minimum_rotation_deg': ROTOR_START_MIN_DEG}


def stop_evidence(event):
    """Recompute whether the recorded stop left the rotor stationary."""
    if not isinstance(event, dict):
        return {'settled': False, 'observable': False, 'sample_count': 0,
                'reason': 'missing_stop_event'}
    window = rotor_window(event.get('settle_samples'))
    lid = event.get('lid_angle_deg')
    command_ok = event.get('command_success') is True
    hold_ok = event.get('hold_command_success') is True
    lid_ok = bool(finite(lid) and abs(float(lid)) <= LID_CLOSED_MAX_DEG)
    settled = bool(command_ok and hold_ok and lid_ok and window['settled'])
    return {'settled': settled, 'observable': window['observable'],
            'sample_count': window['sample_count'], 'window_s': window['window_s'],
            'span_deg': window['span_deg'], 'max_speed_deg_s': window['max_speed_deg_s'],
            'command_success': command_ok, 'hold_command_success': hold_ok,
            'lid_angle_deg': lid, 'minimum_window_s': ROTOR_STOP_WINDOW_S,
            'maximum_speed_deg_s': ROTOR_STOP_MAX_SPEED_DEG_S,
            'maximum_span_deg': ROTOR_STOP_MAX_SPAN_DEG}


def _event_time(row):
    return float(row['sim_time_s']) if isinstance(row, dict) and finite(row.get('sim_time_s')) else None


def _latest_event(records, name, predicate=lambda _row: True):
    rows = [row for row in records
            if isinstance(row, dict) and row.get('event') == name
            and finite(row.get('sim_time_s')) and predicate(row)]
    return max(rows, key=lambda row: float(row['sim_time_s'])) if rows else None


def _ordered(times):
    values = list(times)
    return all(value is not None for value in values) and all(
        earlier <= later + 1e-9 for earlier, later in zip(values, values[1:]))


def evaluate_cycle(records, final, spec=None):
    """Evaluate the full cycle from recorded evidence and a fresh final measurement.

    ``records`` are the appended ``skill-execution.jsonl`` centrifuge events.
    ``final`` is the independently measured end state; the caller states whether
    the lid angle was observed live or reconstructed from recorded joint events.
    ``spec`` supplies optional scene metadata (lid angle, slot frames).
    """
    open_max = lid_open_max_deg(spec)
    start = _latest_event(records, 'centrifuge_start')
    start_time = _event_time(start)
    close = _latest_event(records, 'centrifuge_lid', lambda row: (
        row.get('mode') == 'close' and finite(row.get('angle_deg'))
        and abs(float(row['angle_deg'])) <= LID_CLOSED_MAX_DEG
        and (start_time is None or float(row['sim_time_s']) <= start_time + 1e-9)))
    close_time = _event_time(close)
    # The close skill measures the tube just before and just after closing.
    # The load evidence must be the measurement that preceded the close.
    load = _latest_event(records, 'centrifuge_load_gate', lambda row: (
        row.get('object') == TUBE and row.get('target') == ROTOR_TARGET
        and row.get('passed') is True
        and (close_time is None or float(row['sim_time_s']) <= close_time + 1e-9)))
    motion = _latest_event(records, 'centrifuge_rotor_motion')
    complete = _latest_event(records, 'centrifuge_run_complete')
    stop = _latest_event(records, 'centrifuge_stop')
    reopen = _latest_event(records, 'centrifuge_lid', lambda row: (
        row.get('mode') == 'open' and finite(row.get('angle_deg'))
        and float(row['angle_deg']) <= open_max))
    reopen_time = _event_time(reopen)
    final_close = _latest_event(records, 'centrifuge_lid', lambda row: (
        row.get('mode') == 'close' and finite(row.get('angle_deg'))
        and float(row['angle_deg']) >= -3.0
        and abs(float(row['angle_deg'])) <= LID_CLOSED_MAX_DEG
        and reopen_time is not None and float(row['sim_time_s']) > reopen_time))
    unload = _latest_event(records, 'centrifuge_unload_gate', lambda row: (
        row.get('object') == TUBE and row.get('target') == RACK_TARGET
        and row.get('passed') is True))

    require_closed_end = close_lid_at_end(spec) or (final_close is not None)
    times = {
        'load': _event_time(load), 'close': _event_time(close), 'start': _event_time(start),
        'rotor_motion': _event_time(motion), 'run_complete': _event_time(complete),
        'stop': _event_time(stop), 'reopen': _event_time(reopen),
    }
    if require_closed_end:
        times['final_close'] = _event_time(final_close)
    times['unload'] = _event_time(unload)
    times['final'] = final.get('sim_time_s') if finite(final.get('sim_time_s')) else None
    observed = motion.get('observed_rotation_deg') if motion else None
    motion_lid = motion.get('lid_angle_deg') if motion else None
    start_check = start_evidence(start)
    stop_check = stop_evidence(stop)
    load_ok = bool(
        load is not None and load.get('passed') is True
        and all(finite(load.get(key)) for key in ('horizontal_m', 'vertical_m', 'tilt_rad'))
        and placement_passed({key: load[key] for key in ('horizontal_m', 'vertical_m', 'tilt_rad')}))
    duration_ok = bool(
        complete is not None and complete.get('duration_elapsed') is True
        and finite(complete.get('observed_s')) and finite(complete.get('requested_s'))
        and float(complete['observed_s']) >= float(complete['requested_s']) - 0.2)
    checks = {
        'specified_tube_is_the_workpiece': final.get('object') == TUBE,
        'tube_loaded_in_rotor_slot': load_ok,
        'lid_closed_before_run': close is not None,
        'start_input_recorded': bool(start_check['passed']),
        'rotor_actually_ran': bool(
            motion is not None and motion.get('passed') is True
            and finite(observed) and float(observed) >= ROTOR_RUN_MIN_DEG
            and finite(motion_lid) and abs(float(motion_lid)) <= LID_CLOSED_MAX_DEG),
        'run_duration_elapsed': duration_ok,
        'rotor_stopped_before_lid_open': bool(
            stop_check['settled'] and reopen is not None
            and _event_time(stop) is not None and _event_time(reopen) is not None
            and _event_time(reopen) > _event_time(stop)
            and (motion is None or _event_time(stop) >= _event_time(motion))
            and (start is None or _event_time(stop) >= _event_time(start))),
        'lid_reopened_after_run': bool(
            reopen is not None and motion is not None
            and _event_time(reopen) is not None and _event_time(motion) is not None
            and _event_time(reopen) > _event_time(motion)),
        'tube_returned_to_rack_slot': bool(
            final.get('at_rack') and final.get('upright')
            and final.get('settled') and unload is not None),
        'rotor_empty_after_return': bool(final.get('rotor_empty')),
        **(
            {'lid_closed_at_verdict': bool(
                final_close is not None
                and finite(final.get('lid_angle_deg'))
                and float(final['lid_angle_deg']) >= -3.0
                and abs(float(final['lid_angle_deg'])) <= LID_CLOSED_MAX_DEG)}
            if require_closed_end else
            {'lid_open_at_verdict': bool(
                finite(final.get('lid_angle_deg'))
                and float(final['lid_angle_deg']) <= open_max)}
        ),
        'cycle_order': _ordered(times.values()),
    }
    missing = sorted(name for name, passed in checks.items() if not passed)
    metrics = {
        'times_s': times,
        'load': {key: load.get(key) for key in ('object', 'target', 'phase', 'passed',
                                                'horizontal_m', 'vertical_m', 'tilt_rad')} if load else None,
        'close': {key: close.get(key) for key in ('mode', 'angle_deg', 'passed')} if close else None,
        'start': {key: start.get(key) for key in ('passed', 'start_input', 'command_success',
                                                  'physical_button_pressed', 'rotor_angle_deg',
                                                  'lid_angle_deg')} if start else None,
        'start_check': start_check,
        'rotor_motion': {key: motion.get(key) for key in ('observable', 'observed_rotation_deg',
                                                          'minimum_rotation_deg', 'passed',
                                                          'lid_angle_deg', 'rotor_joint')} if motion else None,
        'stop': {key: stop.get(key) for key in ('passed', 'settled', 'stop_input',
                                                'command_success', 'hold_command_success',
                                                'lid_angle_deg', 'acceptance')} if stop else None,
        'stop_check': stop_check,
        'run_complete': {key: complete.get(key) for key in ('requested_s', 'observed_s',
                                                            'duration_elapsed', 'rotor_motion_observed')}
        if complete else None,
        'reopen': {key: reopen.get(key) for key in ('mode', 'angle_deg', 'after_run')} if reopen else None,
        'final_close': {key: final_close.get(key) for key in ('mode', 'angle_deg', 'post_return')} if final_close else None,
        'unload': {key: unload.get(key) for key in ('object', 'target', 'phase', 'passed')} if unload else None,
        'final': final,
        'missing': missing,
        'tolerances': {
            'placement_horizontal_m': PLACEMENT_HORIZONTAL_M,
            'placement_vertical_m': PLACEMENT_VERTICAL_M,
            'placement_tilt_rad': PLACEMENT_TILT_RAD,
            'lid_closed_max_deg': LID_CLOSED_MAX_DEG,
            'lid_open_max_deg': open_max,
            'rotor_drive_velocity_deg_s': ROTOR_DRIVE_VELOCITY_DEG_S,
            'rotor_start_min_deg': ROTOR_START_MIN_DEG,
            'rotor_run_min_deg': ROTOR_RUN_MIN_DEG,
            'rotor_stop_window_s': ROTOR_STOP_WINDOW_S,
            'rotor_stop_max_speed_deg_s': ROTOR_STOP_MAX_SPEED_DEG_S,
            'rotor_stop_max_span_deg': ROTOR_STOP_MAX_SPAN_DEG,
            'rotor_hold_mode': ROTOR_HOLD_MODE,
            'settle_max_m': SETTLE_MAX_M,
        },
        'evidence_sources': {
            'placed_poses': 'measured object poses',
            'lid_angle': final.get('lid_open_source', 'live_get_articulation_joint_info'),
            'rotor_rotation': 'recorded_get_articulation_joint_info',
            'start_input': 'controlled_simulation_command_with_measured_rotation',
            'rotor_stop': 'recorded_stationary_window_after_stop_command',
            'slot_geometry': 'scene_centrifuge_metadata_with_legacy_fallback',
        },
    }
    return {'passed': not missing, 'checks': checks, 'metrics': metrics, 'missing': missing}


def validate_steps(plan, spec, held, achieved):
    """Validate plan shape, including recovery plans seeded by measured facts."""
    facts = set(achieved)
    loaded = (FACT_LOADED in facts
              or ('released:' + TUBE in facts and 'target:' + ROTOR_TARGET in facts))
    returned = (FACT_RETURNED in facts
                or ('released:' + TUBE in facts and 'target:' + RACK_TARGET in facts))
    lid_open = FACT_OPEN in facts and FACT_CLOSED not in facts
    cycled = FACT_CYCLED in facts
    reopened = FACT_REOPENED in facts
    start_pressed = FACT_START in facts
    waited = FACT_WAITED in facts
    last_target = None

    for step in plan["steps"]:
        name, params = step["skill"], step["parameters"]
        if name == "open_centrifuge_lid":
            if params.get("object") != CENTRIFUGE:
                raise ValueError('The centrifuge is the only lid actuator')
            if start_pressed and not waited:
                raise ValueError('Wait for the requested run and verify the rotor stopped before '
                                 'opening the lid')
            if cycled:
                reopened = True
            lid_open = True
            facts.add(FACT_OPEN)
            facts.discard(FACT_CLOSED)
        elif name == "grasp":
            if params.get("object") != TUBE:
                raise ValueError('Only the specified tube ' + TUBE + ' may be grasped')
            if not lid_open:
                raise ValueError('Open the centrifuge lid before grasping the tube')
        elif name == "move_held":
            if params.get("object") != TUBE:
                raise ValueError('Only the specified tube ' + TUBE + ' may be moved')
            target = params["target"]
            if target == ROTOR_TARGET:
                if not lid_open:
                    raise ValueError('Open the centrifuge lid before loading the rotor')
                if cycled and not reopened:
                    raise ValueError('Reopen the lid before loading a new rotor slot')
            elif target == RACK_TARGET:
                if not (reopened and waited):
                    raise ValueError('Wait for the requested run and reopen the lid before returning '
                                     'the tube to the rack')
            else:
                raise ValueError('Unknown centrifuge target ' + target)
            last_target = target
            facts.add('target:' + target)
        elif name == "release":
            if params.get("object") != TUBE:
                raise ValueError('Only the specified tube ' + TUBE + ' may be released')
            target = last_target
            if target is None:
                if "target:" + RACK_TARGET in facts and reopened and waited:
                    target = RACK_TARGET
                elif "target:" + ROTOR_TARGET in facts:
                    target = ROTOR_TARGET
                elif "target:" + RACK_TARGET in facts:
                    target = RACK_TARGET
            if target == ROTOR_TARGET:
                loaded = True
                facts.add(FACT_LOADED)
            elif target == RACK_TARGET:
                if not (reopened and waited):
                    raise ValueError('Wait for the requested run and reopen the lid before returning '
                                     'the tube to the rack')
                if not loaded:
                    raise ValueError('The tube must be loaded into the rotor slot before it is returned')
                returned = True
                facts.add(FACT_RETURNED)
            else:
                raise ValueError('Release requires a measured rotor or rack target')
            last_target = None
            facts.add('released:' + TUBE)
        elif name == "close_centrifuge_lid":
            if returned and reopened and waited:
                lid_open = False
                facts.add(FACT_CLOSED)
                facts.discard(FACT_OPEN)
            else:
                if "released:" + TUBE not in facts:
                    raise ValueError('Load the tube before closing the lid')
                if not loaded:
                    raise ValueError('The specified tube must be measured in the rotor slot before closing')
                lid_open = False
                cycled = True
                reopened = False
                waited = False
                facts.add(FACT_CLOSED)
                facts.add(FACT_CYCLED)
                facts.discard(FACT_OPEN)
        elif name == "start_centrifuge":
            if not loaded:
                raise ValueError('The specified tube must be loaded before starting')
            if lid_open or FACT_CLOSED not in facts:
                raise ValueError('Close the lid before starting the centrifuge')
            start_pressed = True
            waited = False
            facts.add(FACT_START)
            facts.discard(FACT_RAN)
            facts.discard(FACT_WAITED)
        elif name == "wait_centrifuge":
            if not start_pressed:
                raise ValueError('Start the centrifuge before waiting for the run')
            if lid_open:
                raise ValueError('The lid must stay closed during the requested run')
            waited = True
            facts.add(FACT_WAITED)
        elif name == "verify_relation":
            if params.get("object") != TUBE or params.get("relation") != RELATION:
                raise ValueError('Only the intermediate load relation may be verified: ' + RELATION)
            if not loaded or "released:" + TUBE not in facts:
                raise ValueError('Measure the specified tube in its rotor slot after release')
            facts.add('relation:' + RELATION)
        elif name == "verify_task":
            if not returned:
                raise ValueError('Return the specified tube to its rack slot before final verification')
            if not waited:
                raise ValueError('Wait for the requested centrifuge run before final verification')
            if not reopened:
                raise ValueError('Reopen the lid before final verification')
            if close_lid_at_end(spec) and lid_open:
                raise ValueError('Close the centrifuge lid after returning the tube before final verification')
        else:
            raise ValueError('Skill does not belong to the centrifuge cycle: ' + name)


def verify_task(executor):
    from centrifuge_skills import CentrifugeSkills
    from skill_executor import SkillFailure

    skills = getattr(executor, 'centrifuge', None)
    if skills is None:
        skills = CentrifugeSkills(executor)
    try:
        skills.verify_centrifuge({})
    except SkillFailure:
        # Keep the measured terminal checks in the failure details.
        raise
    except Exception:
        return False
    return True


def verify_relation(executor, params):
    if params.get("relation") != RELATION or params.get("object") != TUBE:
        return False
    from centrifuge_skills import CentrifugeSkills

    skills = getattr(executor, 'centrifuge', None)
    if skills is None:
        skills = CentrifugeSkills(executor)
    # Intermediate load check only.  Final acceptance is verify_task.
    return bool(skills.verify_tube_in_rotor_slot())


def audit(run, _raw, frames):
    """Recompute placement, tube identity and evidence order from the recording."""
    from scene_contract import read_json

    run = Path(run)
    launch = read_json(run / "launch.json") if (run / "launch.json").is_file() else {}
    checks = {"enough_recorded_observations": len(frames) >= TAIL_FRAMES}
    metrics = {"frames": len(frames), "robot_id": launch.get("robot_id")}
    if not checks["enough_recorded_observations"]:
        return checks, metrics
    scene_path = (run / "tasks" / str(launch.get("task")) / str(launch.get("scene"))
                  / "scene_info.json")
    if not scene_path.is_file():
        checks["recorded_scene_available"] = False
        return checks, metrics
    checks["recorded_scene_available"] = True
    scene = read_json(scene_path)
    spec = bind(scene, launch.get("robot_id"))
    tube_objects = spec.get("tube_objects") or [TUBE]

    def frame_pose(frame, name):
        row = (frame.get("objects") or {}).get("World_Objects_" + name + "_entity")
        if not isinstance(row, dict):
            return None
        try:
            pose = np.asarray(row["pose"], dtype=float)
        except (KeyError, TypeError, ValueError):
            return None
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            return None
        return pose

    rows = []
    for frame in frames:
        rows.append({
            "time": frame.get("time_stamp"),
            "centrifuge": frame_pose(frame, CENTRIFUGE),
            "rack": frame_pose(frame, RACK),
            "tubes": {name: frame_pose(frame, name) for name in tube_objects},
        })
    complete_rows = [row for row in rows
                     if row["centrifuge"] is not None and row["rack"] is not None
                     and all(pose is not None for pose in row["tubes"].values())]
    metrics["complete_pose_rows"] = len(complete_rows)
    checks["required_object_poses_recorded"] = len(complete_rows) == len(rows)
    if len(complete_rows) < TAIL_FRAMES:
        return checks, metrics

    tail = complete_rows[-TAIL_FRAMES:]
    tail_start = len(complete_rows) - len(tail)
    load_indices = []
    for index, row in enumerate(complete_rows):
        target = slot_pose(row["centrifuge"], ROTOR_TARGET, spec)
        if placement_passed(placement_error(row["tubes"][TUBE], target)):
            load_indices.append(index)
    checks["raw_tube_loaded_in_rotor_slot"] = len(load_indices) >= MIN_LOAD_FRAMES
    checks["raw_load_precedes_final_rack"] = bool(load_indices and max(load_indices) < tail_start)

    rack_errors = []
    for row in tail:
        target = slot_pose(row["rack"], RACK_TARGET, spec)
        rack_errors.append(placement_error(row["tubes"][TUBE], target))
    checks["raw_tube_returned_to_rack_slot"] = all(
        placement_passed(error) for error in rack_errors)
    metrics["rack_tail_max_horizontal_m"] = max(
        (error["horizontal_m"] for error in rack_errors), default=None)
    metrics["rack_tail_max_vertical_m"] = max(
        (abs(error["vertical_m"]) for error in rack_errors), default=None)
    metrics["rack_tail_max_tilt_rad"] = max(
        (error["tilt_rad"] for error in rack_errors), default=None)

    checks["raw_rotor_empty_after_return"] = all(
        all(not in_rotor(row["tubes"][name], row["centrifuge"], spec) for name in tube_objects)
        for row in tail)

    displacements = {}
    for name in tube_objects:
        if name == TUBE:
            positions = np.asarray([row["tubes"][name][:3, 3] for row in complete_rows])
        else:
            # A rack that shifts with the table must not look like a tube moved.
            positions = np.asarray([
                (np.linalg.inv(row["rack"]) @ row["tubes"][name])[:3, 3]
                for row in complete_rows])
        displacements[name] = float(np.linalg.norm(positions - positions[0], axis=1).max())
    checks["raw_only_specified_tube_moved"] = bool(
        displacements[TUBE] >= TUBE_MUST_MOVE_MIN_M
        and all(displacements[name] <= OTHER_TUBE_MAX_M
                for name in tube_objects if name != TUBE))
    metrics["tube_displacements_m"] = displacements

    events = []
    event_path = run / "evidence" / "skill-execution.jsonl"
    malformed = 0
    if event_path.is_file():
        for line in event_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(row, dict) and str(row.get("event", "")).startswith("centrifuge_"):
                events.append(row)
    checks["recorded_centrifuge_events_available"] = bool(events)
    metrics["centrifuge_events"] = len(events)
    metrics["malformed_event_lines"] = malformed

    lid_events = [row for row in events
                  if row.get("event") == "centrifuge_lid"
                  and finite(row.get("sim_time_s")) and finite(row.get("angle_deg"))]
    latest_lid = (max(lid_events, key=lambda row: float(row["sim_time_s"])) if lid_events else None)
    last = complete_rows[-1]
    target = slot_pose(last["rack"], RACK_TARGET, spec)
    final_error = placement_error(last["tubes"][TUBE], target)
    positions = np.asarray([row["tubes"][TUBE][:3, 3] for row in tail])
    settled = float(np.linalg.norm(positions - positions[0], axis=1).max()) <= SETTLE_MAX_M
    rotor_contents = [name for name in tube_objects
                      if in_rotor(last["tubes"][name], last["centrifuge"], spec)]
    final = {
        "object": TUBE,
        "at_rack": bool(placement_passed(final_error)),
        "upright": bool(final_error["tilt_rad"] <= PLACEMENT_TILT_RAD),
        "settled": settled,
        "rotor_empty": not rotor_contents,
        "rotor_contents": rotor_contents,
        "lid_angle_deg": float(latest_lid["angle_deg"]) if latest_lid else None,
        "lid_open_source": "recorded_joint_event",
        "rack_error": final_error,
        "sim_time_s": float(last["time"]) if finite(last["time"]) else None,
    }
    evaluation = evaluate_cycle(events, final, spec)
    checks.update(evaluation["checks"])
    verdicts = [row for row in events
                if row.get("event") == "centrifuge_verdict" and finite(row.get("sim_time_s"))]
    latest_verdict = (max(verdicts, key=lambda row: float(row["sim_time_s"])) if verdicts else None)
    checks["runtime_verdict_passed"] = bool(
        latest_verdict is not None and latest_verdict.get("passed") is True)
    metrics.update(evaluation["metrics"])
    metrics["final"] = final
    metrics["load_frames"] = len(load_indices)
    return checks, metrics

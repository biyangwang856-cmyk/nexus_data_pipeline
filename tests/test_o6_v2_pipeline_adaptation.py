"""Regression tests for the G2_crsB_o6_v2 dexterous centrifuge pipeline adaptation."""

import ast
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import collection_control
import robot_adapters
import task_plugins

REPO = Path(__file__).resolve().parents[1]


def _pose(x, y, z):
    pose = np.eye(4)
    pose[:3, 3] = [x, y, z]
    return pose.tolist()


def _o6_scene():
    return {
        'task_template': 'centrifuge_cycle',
        'scene_id': '0',
        'official_instruction': {'instruction': 'centrifuge cycle with closed lid'},
        'layout': {
            name: {
                'usd': name,
                'entity_local_bbox': {'min': [0.0, 0.0, 0.0], 'max': [0.1, 0.1, 0.1]},
            }
            for name in ('centrifuge', 'rack', 'tube_0', 'tube_1', 'tube_2')
        },
        'centrifuge': {
            'lid_open_deg': 65.0,
            'rotor_center_local_m': [0.0, 0.19, 0.26],
            'rotor_slot_local_m': [0.0, 0.135, 0.1685],
            'rack_slot_local_m': [-0.02838, -0.01750, 0.0005],
        },
    }


def _o6_closed_plan():
    return {
        'steps': [
            {'id': 's01', 'skill': 'open_centrifuge_lid', 'parameters': {'object': 'centrifuge', 'role': 'operator'}},
            {'id': 's02', 'skill': 'grasp', 'parameters': {'object': 'tube_0', 'role': 'operator', 'grasp_profile': 'topdown_box'}},
            {'id': 's03', 'skill': 'move_held', 'parameters': {'object': 'tube_0', 'role': 'operator', 'target': 'rotor_slot_front'}},
            {'id': 's04', 'skill': 'release', 'parameters': {'object': 'tube_0', 'role': 'operator', 'mode': 'gentle'}},
            {'id': 's05', 'skill': 'close_centrifuge_lid', 'parameters': {'object': 'centrifuge', 'role': 'operator'}},
            {'id': 's06', 'skill': 'start_centrifuge', 'parameters': {'object': 'centrifuge', 'role': 'operator'}},
            {'id': 's07', 'skill': 'wait_centrifuge', 'parameters': {'object': 'centrifuge', 'seconds': 3.0}},
            {'id': 's08', 'skill': 'open_centrifuge_lid', 'parameters': {'object': 'centrifuge', 'role': 'operator'}},
            {'id': 's09', 'skill': 'grasp', 'parameters': {'object': 'tube_0', 'role': 'operator', 'grasp_profile': 'topdown_box'}},
            {'id': 's10', 'skill': 'move_held', 'parameters': {'object': 'tube_0', 'role': 'operator', 'target': 'rack_slot_front'}},
            {'id': 's11', 'skill': 'release', 'parameters': {'object': 'tube_0', 'role': 'operator', 'mode': 'gentle'}},
            {'id': 's12', 'skill': 'close_centrifuge_lid', 'parameters': {'object': 'centrifuge', 'role': 'operator'}},
            {'id': 's13', 'skill': 'verify_task', 'parameters': {}},
        ]
    }


class G2O6AdapterTests(unittest.TestCase):
    def test_load_g2crsb_o6_v2_adapter_and_extra_mounts(self):
        adapter = robot_adapters.load_robot('g2crsb_o6_v2', root=REPO)
        self.assertIsInstance(adapter, robot_adapters.G2O6Adapter)
        self.assertEqual(adapter.config['scene_task_prefix'], 'g2crsb_o6_v2_finemanip_')
        self.assertIn('dexterous_hand_o6', adapter.capabilities)

        with tempfile.TemporaryDirectory() as tmp:
            yml = Path(tmp) / 'G2_o6_v2.yml'
            yml.write_text('robot_cfg: {}\n', encoding='utf-8')
            cal = {
                'container_planner_urdf': '/a/robot.urdf',
                'native_urdf': '/b/G2_crsB_o6_v2.urdf',
                'host_curobo_yml': str(yml),
                'container_curobo_yml': '/workspace/config/curobo/G2_o6_v2.yml',
            }
            self.assertEqual(
                adapter.calibrated_urdf_targets(cal),
                ('/a/robot.urdf', '/b/G2_crsB_o6_v2.urdf'),
            )
            self.assertEqual(
                adapter.extra_mounts(cal),
                [(str(yml), '/workspace/config/curobo/G2_o6_v2.yml', 'ro')],
            )


class CentrifugeClosedLidContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = task_plugins.load('centrifuge_cycle')

    def _events(self, *, include_final_close=True, final_close_deg=-0.01):
        events = [
            {'event': 'centrifuge_load_gate', 'object': 'tube_0', 'target': 'rotor_slot_front',
             'phase': 'before_close', 'passed': True, 'sim_time_s': 1.0,
             'horizontal_m': 0.0005, 'vertical_m': 0.001, 'tilt_rad': 0.02},
            {'event': 'centrifuge_lid', 'mode': 'close', 'angle_deg': -0.02, 'sim_time_s': 2.0},
            {'event': 'centrifuge_start', 'passed': True,
             'start_input': 'controlled_simulation_command', 'physical_button_pressed': False,
             'command_success': True, 'lid_angle_deg': -0.02, 'rotor_angle_deg': 0.0,
             'sim_time_s': 2.5,
             'start_samples': [{'sim_time_s': 2.5, 'rotor_angle_deg': 0.0},
                               {'sim_time_s': 2.8, 'rotor_angle_deg': 35.0}]},
            {'event': 'centrifuge_rotor_motion', 'passed': True,
             'observed_rotation_deg': 2870.0, 'lid_angle_deg': -0.01,
             'sim_time_s': 5.5, 'minimum_rotation_deg': 20.0},
            {'event': 'centrifuge_run_complete', 'requested_s': 3.0, 'observed_s': 3.0,
             'duration_elapsed': True, 'sim_time_s': 5.5},
            {'event': 'centrifuge_stop', 'passed': True, 'settled': True,
             'stop_input': 'controlled_simulation_command', 'command_success': True,
             'hold_command_success': True, 'lid_angle_deg': -0.01, 'sim_time_s': 6.0,
             'settle_samples': [{'sim_time_s': 5.5 + 0.1 * i, 'rotor_angle_deg': 120.0}
                                for i in range(6)]},
            {'event': 'centrifuge_lid', 'mode': 'open', 'angle_deg': -64.0, 'sim_time_s': 7.0},
        ]
        if include_final_close:
            events.append({
                'event': 'centrifuge_lid', 'mode': 'close', 'post_return': True,
                'angle_deg': final_close_deg, 'sim_time_s': 9.0,
            })
        events.extend([
            {'event': 'centrifuge_unload_gate', 'object': 'tube_0',
             'target': 'rack_slot_front', 'passed': True, 'sim_time_s': 9.5},
            {'event': 'centrifuge_verdict', 'passed': True, 'sim_time_s': 9.6},
        ])
        return events

    def test_bind_defaults_close_lid_at_end_by_robot(self):
        self.assertTrue(self.contract.bind(_o6_scene(), 'g2crsb_o6_v2')['close_lid_at_end'])
        self.assertFalse(self.contract.bind(_o6_scene(), 'g2crsb90d')['close_lid_at_end'])

    def test_validate_steps_requires_final_close_for_o6_v2(self):
        spec = self.contract.bind(_o6_scene(), 'g2crsb_o6_v2')
        plan = _o6_closed_plan()
        self.contract.validate_steps(plan, spec, {}, [])

        open_end_plan = {'steps': [s for s in plan['steps'] if s['id'] != 's12']}
        with self.assertRaisesRegex(ValueError, 'Close the centrifuge lid after returning'):
            self.contract.validate_steps(open_end_plan, spec, {}, [])

    def test_evaluate_cycle_and_audit_accept_o6_v2_closed_lid_episode(self):
        scene = _o6_scene()
        spec = self.contract.bind(scene, 'g2crsb_o6_v2')
        final = {
            'object': 'tube_0', 'at_rack': True, 'upright': True, 'settled': True,
            'rotor_empty': True, 'rotor_contents': [], 'lid_angle_deg': -0.01,
            'lid_open_source': 'live_project_lid_pose', 'sim_time_s': 9.6,
        }
        res = self.contract.evaluate_cycle(self._events(), final, spec)
        self.assertTrue(res['passed'], res['missing'])
        self.assertTrue(res['checks']['lid_closed_at_verdict'])
        self.assertNotIn('lid_open_at_verdict', res['checks'])

        bad_final = dict(final, lid_angle_deg=-64.0)
        res_bad = self.contract.evaluate_cycle(
            self._events(include_final_close=False), bad_final, spec)
        self.assertFalse(res_bad['passed'])
        self.assertIn('lid_closed_at_verdict', res_bad['missing'])

        centrifuge = _pose(0.0, -0.28, 0.73)
        rack = _pose(0.36, -0.38, 0.73)
        tube_rack = _pose(0.36 - 0.02838, -0.38 - 0.01750, 0.73 + 0.0005)
        tube_rotor = _pose(0.0, -0.28 + 0.135, 0.73 + 0.1685)
        tube_1 = _pose(0.36662, -0.3975, 0.7305)
        tube_2 = _pose(0.40162, -0.3975, 0.7305)
        frames = []
        for idx in range(60):
            t0 = tube_rack if idx < 20 or idx >= 40 else tube_rotor
            frames.append({
                'time_stamp': 8.0 + idx / 30.0,
                'objects': {
                    'World_Objects_centrifuge_entity': {'pose': centrifuge},
                    'World_Objects_rack_entity': {'pose': rack},
                    'World_Objects_tube_0_entity': {'pose': t0},
                    'World_Objects_tube_1_entity': {'pose': tube_1},
                    'World_Objects_tube_2_entity': {'pose': tube_2},
                },
            })
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            task = 'g2crsb_o6_v2_finemanip_centrifuge_cycle'
            (run / 'evidence').mkdir(parents=True)
            scene_dir = run / 'tasks' / task / '0'
            scene_dir.mkdir(parents=True)
            (run / 'launch.json').write_text(json.dumps(
                {'task': task, 'scene': '0', 'robot_id': 'g2crsb_o6_v2'}))
            (scene_dir / 'scene_info.json').write_text(json.dumps(scene))
            (run / 'evidence' / 'skill-execution.jsonl').write_text(
                '\n'.join(json.dumps(e) for e in self._events()) + '\n')
            checks, _metrics = self.contract.audit(run, run / 'raw', frames)
        self.assertTrue(checks and all(checks.values()), checks)
        self.assertTrue(checks['lid_closed_at_verdict'])


class ExportLerobotO6ZeroShiftTests(unittest.TestCase):
    def _write_urdf(self, path, joint_names):
        lines = ['<robot name="g2_o6_test">']
        for name in joint_names:
            jtype = 'prismatic' if 'body_joint1' in name else 'revolute'
            lines.append(f'  <joint name="{name}" type="{jtype}"><limit velocity="2.0"/></joint>')
        lines.append('</robot>')
        path.write_text('\n'.join(lines), encoding='utf-8')

    def _load_export_lerobot(self):
        stubs = {}
        try:
            import av  # noqa: F401
        except ImportError:
            stubs['av'] = types.ModuleType('av')
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            stubs['pyarrow'] = types.ModuleType('pyarrow')
            stubs['pyarrow.parquet'] = types.ModuleType('pyarrow.parquet')
        with mock.patch.dict(sys.modules, stubs):
            import importlib
            if 'export_lerobot' in sys.modules:
                return importlib.reload(sys.modules['export_lerobot'])
            return importlib.import_module('export_lerobot')

    def test_native_arrays_uses_52dof_measured_commands_when_state_json_mismatches(self):
        export_lerobot = self._load_export_lerobot()
        joint_names = [f'j_{i:02d}' for i in range(52)]
        joint_names[0] = 'idx01_body_joint1'
        joint_names[2] = 'idx11_head_joint1'
        joint_names[3] = 'idx12_head_joint2'
        joint_names[4] = 'idx13_head_joint3'

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'raw').mkdir(parents=True)
            (run / 'evidence').mkdir(parents=True)
            (run / 'source').mkdir(parents=True)
            self._write_urdf(run / 'source' / 'robot.urdf', joint_names)

            # Simulate GenieSim upstream Omnipicker bug: 46 names, 30 positions.
            frames = []
            for k in range(5):
                frames.append({
                    'time_stamp': round(k / 30.0, 4),
                    'robot': {
                        'joints': {
                            'joint_name': [f'omnipicker_bug_{i}' for i in range(46)],
                            'joint_position': [0.0] * 30,
                        }
                    },
                })
            (run / 'raw' / 'state.json').write_text(json.dumps({'frames': frames}), encoding='utf-8')

            commands = []
            for k in range(5):
                measured = [0.01 * i + 0.001 * k for i in range(52)]
                measured[2], measured[3], measured[4] = 0.0, -0.001, 0.45
                applied = [v + 0.005 for v in measured]
                commands.append({
                    'sim_time': k / 30.0,
                    'joint_names': joint_names,
                    'measured_joint_positions_before': measured,
                    'applied_joint_positions': applied,
                    'applied_joint_velocities': [0.0] * 52,
                    'applied_joint_efforts': [0.0] * 52,
                    'drive_stiffness': [100.0] * 52,
                    'drive_damping': [10.0] * 52,
                    'drive_max_efforts': [50.0] * 52,
                })
            (run / 'evidence' / 'native-control-commands.jsonl').write_text(
                '\n'.join(json.dumps(c) for c in commands) + '\n', encoding='utf-8')

            cols, spec = export_lerobot.native_arrays(run, require_gains=True)
            self.assertEqual(spec['action_dimension'], 52)
            self.assertEqual(spec['state_source'], 'native_control_commands_measured_before')
            self.assertEqual(cols['observation.state'].shape, (5, 52))
            self.assertEqual(cols['action'].shape, (5, 52))
            np.testing.assert_allclose(cols['observation.state'][0, 2:5], [0.0, -0.001, 0.45], atol=1e-6)
            self.assertEqual(spec['position_units'][0], 'm')
            self.assertEqual(spec['position_units'][4], 'rad')

    def test_native_arrays_preserves_state_json_path_when_joints_match(self):
        export_lerobot = self._load_export_lerobot()
        joint_names = ['idx01_body_joint1', 'idx21_arm_l_joint1', 'idx61_arm_r_joint1']
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'raw').mkdir(parents=True)
            (run / 'evidence').mkdir(parents=True)
            (run / 'source').mkdir(parents=True)
            self._write_urdf(run / 'source' / 'robot.urdf', joint_names)
            frames = [{
                'time_stamp': round(k / 30.0, 4),
                'robot': {'joints': {'joint_name': joint_names, 'joint_position': [0.1, 0.2 + 0.01 * k, -0.3]}},
            } for k in range(4)]
            (run / 'raw' / 'state.json').write_text(json.dumps({'frames': frames}), encoding='utf-8')
            commands = [{
                'sim_time': k / 30.0,
                'joint_names': joint_names,
                'applied_joint_positions': [0.1, 0.25 + 0.01 * k, -0.3],
                'applied_joint_velocities': [0.0, 0.0, 0.0],
                'applied_joint_efforts': [0.0, 0.0, 0.0],
                'drive_stiffness': [100.0, 100.0, 100.0],
                'drive_damping': [10.0, 10.0, 10.0],
                'drive_max_efforts': [50.0, 50.0, 50.0],
            } for k in range(4)]
            (run / 'evidence' / 'native-control-commands.jsonl').write_text(
                '\n'.join(json.dumps(c) for c in commands) + '\n', encoding='utf-8')

            cols, spec = export_lerobot.native_arrays(run, require_gains=True)
            self.assertEqual(spec['state_source'], 'state_json')
            self.assertEqual(cols['observation.state'].shape, (4, 3))
            np.testing.assert_allclose(cols['observation.state'][2], [0.1, 0.22, -0.3], atol=1e-6)


class RuntimeServerAndLauncherPortabilityTests(unittest.TestCase):
    def test_run_collection_server_preserves_upstream_exact_render_and_authored_cameras(self):
        src = (REPO / 'run_collection_server.py').read_text(encoding='utf-8')
        ast.parse(src)
        self.assertIn('GENIE_EXACT_RENDER_CAMERA', src)
        self.assertIn('update_wrist_cameras', src)
        self.assertIn('GENIE_CAMERA_PRESERVE_AUTHORED', src)
        self.assertIn('live_rigid_wrist_authored', src)

    def test_collection_control_defaults_remain_portable(self):
        src = (REPO / 'collection_control.py').read_text(encoding='utf-8')
        ast.parse(src)
        self.assertIn('GENIE_DOCKER_SOCKET', src)
        self.assertIn('GENIE_COLLECTION_IMAGE', src)
        self.assertIn('GENIE_PRIMARY_GPU', src)
        self.assertIn('GENIE_CAMERA_PRESERVE_AUTHORED', src)
        self.assertGreaterEqual(collection_control.EPISODE_TIMEOUT_S, 3450)


if __name__ == '__main__':
    unittest.main()

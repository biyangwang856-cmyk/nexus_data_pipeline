import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from xpr_path_planner import coupled_mask, remember_release, resample

from robot_adapters import load_robot
from skill_registry import validate_plan
from task_geometry import task_spec
from prepare_skill_plans import retrieval


class BalancePlanTests(unittest.TestCase):
    def setUp(self):
        bbox = {'min': [-.1, -.1, 0.], 'max': [.1, .1, .3]}
        scene = {'task_template': 'weigh_medicine_vial', 'scene_id': '0',
                 'official_instruction': {'instruction': 'Weigh the vial.'},
                 'balance': {'door': 'door_top', 'entry': 'top'},
                 'layout': {name: {'usd': name, 'registered': True, 'entity_local_bbox': bbox}
                            for name in ('balance', 'medicine_vial')}}
        self.robot = load_robot(root=Path(__file__).resolve().parents[1])
        self.spec = task_spec(scene, self.robot.robot_id)
        vial = {'object': 'medicine_vial', 'role': 'operator'}
        door = {'object': 'balance', 'role': 'operator'}
        steps = [('slide_balance_door', {**door, 'mode': 'open'}),
                 ('grasp', {**vial, 'grasp_profile': 'medicine_vial'}),
                 ('move_held', {**vial, 'target': 'balance_pan'}),
                 ('release', {**vial, 'mode': 'gentle'}), ('retreat', {'role': 'operator'}),
                 ('slide_balance_door', {**door, 'mode': 'close'}), ('verify_task', {})]
        self.plan = {'version': 1, 'robot_id': self.robot.robot_id, 'task_id': self.spec['task_id'],
                     'scene_id': '0', 'role_bindings': {'operator': 'right'},
                     'steps': [{'id': str(i), 'skill': skill, 'parameters': params}
                               for i, (skill, params) in enumerate(steps)]}

    def test_weighing_order(self):
        self.assertIs(validate_plan(self.plan, self.spec, self.robot), self.plan)
        del self.plan['steps'][4]
        with self.assertRaisesRegex(ValueError, 'Withdraw'):
            validate_plan(self.plan, self.spec, self.robot)

    def test_closed_door_rejected(self):
        del self.plan['steps'][0]
        with self.assertRaisesRegex(ValueError, 'Open'):
            validate_plan(self.plan, self.spec, self.robot)

    def test_xpr_wrist_coupling_applies_to_sum_and_difference(self):
        names = ['idx67_arm_r_joint7', 'idx66_arm_r_joint6']
        targets = np.array([[1.3, .50], [1.45, .50], [-1.45, .50], [1.42, .50]])
        self.assertEqual(coupled_mask(targets, names).tolist(), [True, False, False, True])

    def test_xpr_resampling_preserves_limits_and_endpoints(self):
        names = ['idx67_arm_r_joint7', 'idx66_arm_r_joint6']
        sparse = np.array([[1.1, -.2], [1.1, .2], [.9, .4]])
        path = resample(sparse, 120)
        np.testing.assert_array_equal(path[[0, -1]], sparse[[0, -1]])
        self.assertTrue(coupled_mask(path, names).all())
        self.assertLessEqual(float(np.max(np.abs(np.diff(path, axis=0)))), .35/120+1e-12)

    def test_release_preflight_saves_the_checked_branch_from_measured_joints(self):
        controller = SimpleNamespace()
        start = np.array([.2, .3])
        waypoints = np.array([[.21, .31], [.22, .32]])
        motion = object()
        phase = {'name': 'clear_weighing_pan', 'poses': [[[1.]]]}
        result = {'motion': motion, 'names': ['joint1', 'joint2'], 'phases': {phase['name']: waypoints}}

        remember_release(controller, result, phase, start)

        saved_motion, names, poses, path = controller._project_xpr_release
        self.assertIs(saved_motion, motion)
        self.assertEqual(names, result['names'])
        self.assertEqual(poses, phase['poses'])
        np.testing.assert_array_equal(path, np.vstack((start, waypoints)))

    def test_registered_assets_extend_an_older_semantic_index(self):
        with TemporaryDirectory() as folder:
            asset = Path(folder) / 'file.usda'
            asset.touch()
            indexed = {'asset_id': 'medicine_vial', 'usd': str(asset), 'interaction': str(asset)}
            new = {'asset_id': 'balance', 'usd': str(asset), 'interaction': str(asset), 'text': 'balance'}

            class Embedding:
                def embed(self, texts):
                    return [[0., 1.] for _ in texts], {'model': 'text-embedding-v4'}

            with patch('prepare_skill_plans.load_index', return_value=([indexed], np.array([[1., 0.]]))), \
                    patch('prepare_skill_plans.catalog', return_value=[new]) as catalog:
                result = retrieval(Embedding(), ['analytical balance'], [self.spec])
            catalog.assert_called_once_with({'balance'})
            self.assertEqual(result['scene_constrained_selection']['0']['balance']['asset_id'], 'balance')

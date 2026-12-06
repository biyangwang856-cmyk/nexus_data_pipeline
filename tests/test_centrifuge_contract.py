"""Terminal acceptance regressions for the centrifuge cycle contract.

These tests do not start the simulator and do not import pxr.  They pin the
distinction between the intermediate load relation and final acceptance, and
they make a missing rotor-rotation record a hard audit failure.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import task_plugins

SCENE_ID = '0'
TASK = 'g2crsb90d_finemanip_centrifuge_cycle'


def _pose(x, y, z):
    pose = np.eye(4)
    pose[:3, 3] = [x, y, z]
    return pose.tolist()


CENTRIFUGE = _pose(-0.08, -0.18, 0.73)
RACK = _pose(0.30, -0.18, 0.73)
TUBE_0_RACK = _pose(0.24, -0.2025, 0.74)
TUBE_1 = _pose(0.30, -0.2025, 0.74)
TUBE_2 = _pose(0.36, -0.2025, 0.74)


def _scene():
    return {
        'task_template': 'centrifuge_cycle',
        'scene_id': SCENE_ID,
        'official_instruction': {'instruction': 'centrifuge cycle'},
        'layout': {name: {'usd': name, 'entity_local_bbox': {'min': [0, 0, 0],
                                                             'max': [1, 1, 1]}}
                   for name in ('centrifuge', 'rack', 'tube_0', 'tube_1', 'tube_2')},
        'centrifuge': {'rotor_center_local_m': [0.0, 0.190, 0.260]},
    }


class CentrifugeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = task_plugins.load('centrifuge_cycle')

    def _events(self, rotor_rotation_deg=360.0, motion_event=True):
        events = [
            {'event': 'centrifuge_load_gate', 'object': 'tube_0',
             'target': 'rotor_slot_front', 'phase': 'before_close', 'passed': True,
             'sim_time_s': 0.5, 'horizontal_m': 0.0, 'vertical_m': 0.0, 'tilt_rad': 0.0},
            {'event': 'centrifuge_lid', 'mode': 'close', 'angle_deg': 0.2, 'sim_time_s': 0.6},
            {'event': 'centrifuge_start', 'passed': True,
             'start_input': 'controlled_simulation_command', 'physical_button_pressed': False,
             'command_success': True, 'lid_angle_deg': 0.2, 'rotor_angle_deg': 0.0,
             'sim_time_s': 0.7,
             'start_samples': [{'sim_time_s': 0.7, 'rotor_angle_deg': 0.0},
                               {'sim_time_s': 1.0, 'rotor_angle_deg': 30.0}]},
            {'event': 'centrifuge_run_complete', 'requested_s': 3.0, 'observed_s': 3.0,
             'duration_elapsed': True, 'sim_time_s': 1.0},
            {'event': 'centrifuge_stop', 'passed': True, 'settled': True,
             'stop_input': 'controlled_simulation_command', 'command_success': True,
             'hold_command_success': True, 'lid_angle_deg': 0.1, 'sim_time_s': 1.5,
             'settle_samples': [{'sim_time_s': 1.0 + 0.1 * index,
                                 'rotor_angle_deg': 300.0} for index in range(6)]},
            {'event': 'centrifuge_lid', 'mode': 'open', 'angle_deg': -105.0, 'sim_time_s': 1.6},
            {'event': 'centrifuge_unload_gate', 'object': 'tube_0',
             'target': 'rack_slot_front', 'passed': True, 'sim_time_s': 1.7},
            {'event': 'centrifuge_verdict', 'passed': True, 'sim_time_s': 1.7},
        ]
        if motion_event:
            events.insert(3, {'event': 'centrifuge_rotor_motion', 'passed': True,
                              'observed_rotation_deg': rotor_rotation_deg,
                              'lid_angle_deg': 0.1, 'sim_time_s': 1.0,
                              'minimum_rotation_deg': 20.0})
        return events

    def _final(self):
        return {'object': 'tube_0', 'at_rack': True, 'upright': True, 'settled': True,
                'rotor_empty': True, 'rotor_contents': [], 'lid_angle_deg': -105.0,
                'lid_open_source': 'live_get_articulation_joint_info', 'sim_time_s': 1.9}

    def _frames(self, tube_0_loader=None):
        rotor_world = (np.asarray(CENTRIFUGE)
                       @ np.r_[np.array([0.0, 0.135, 0.225]), 1.0])
        tube_0_rotor = _pose(*rotor_world[:3])
        frames = []
        for index in range(60):
            tube_0 = tube_0_loader(index, tube_0_rotor) if tube_0_loader else (
                TUBE_0_RACK if index < 20 or index >= 40 else tube_0_rotor)
            frames.append({
                'time_stamp': index / 30,
                'objects': {
                    'World_Objects_centrifuge_entity': {'pose': CENTRIFUGE},
                    'World_Objects_rack_entity': {'pose': RACK},
                    'World_Objects_tube_0_entity': {'pose': tube_0},
                    'World_Objects_tube_1_entity': {'pose': TUBE_1},
                    'World_Objects_tube_2_entity': {'pose': TUBE_2},
                },
            })
        return frames

    def _recording(self, root, events, frames):
        run = Path(root)
        (run / 'evidence').mkdir(parents=True)
        scene_dir = run / 'tasks' / TASK / SCENE_ID
        scene_dir.mkdir(parents=True)
        (run / 'launch.json').write_text(json.dumps(
            {'task': TASK, 'scene': SCENE_ID, 'robot_id': 'g2crsb90d'}))
        (scene_dir / 'scene_info.json').write_text(json.dumps(_scene()))
        (run / 'evidence' / 'skill-execution.jsonl').write_text(
            '\n'.join(json.dumps(event) for event in events) + '\n')
        return run

    # ------------------------------------------------- intermediate vs final
    def test_intermediate_relation_does_not_satisfy_final_acceptance(self):
        class FakeCentrifuge:
            def verify_tube_in_rotor_slot(self):
                return True

            def verify_centrifuge(self, params):
                raise RuntimeError('final acceptance not reached')

        class FakeExecutor:
            centrifuge = FakeCentrifuge()

        executor = FakeExecutor()
        self.assertTrue(self.contract.verify_relation(
            executor, {'relation': self.contract.RELATION, 'object': self.contract.TUBE}))
        self.assertFalse(self.contract.verify_task(executor))
        self.assertFalse(self.contract.verify_relation(
            executor, {'relation': 'tube_returned_to_rack', 'object': self.contract.TUBE}))

    # ------------------------------------------------------- terminal evidence
    def test_a_requested_start_and_elapsed_wait_do_not_prove_a_run(self):
        evaluation = self.contract.evaluate_cycle(
            self._events(rotor_rotation_deg=0.0), self._final())
        self.assertFalse(evaluation['passed'])
        self.assertIn('rotor_actually_ran', evaluation['missing'])
        self.assertTrue(evaluation['checks']['start_input_recorded'])
        self.assertTrue(evaluation['checks']['run_duration_elapsed'])

    def test_missing_rotation_record_fails_even_with_every_other_stage(self):
        evaluation = self.contract.evaluate_cycle(
            self._events(motion_event=False), self._final())
        self.assertFalse(evaluation['passed'])
        self.assertIn('rotor_actually_ran', evaluation['missing'])

    def test_lid_reopened_before_rotation_is_rejected(self):
        events = self._events()
        for event in events:
            if event['event'] == 'centrifuge_lid' and event['mode'] == 'open':
                event['sim_time_s'] = 0.9
        evaluation = self.contract.evaluate_cycle(events, self._final())
        self.assertFalse(evaluation['passed'])
        self.assertIn('lid_reopened_after_run', evaluation['missing'])

    def test_rotor_must_be_measured_stopped_before_the_lid_reopens(self):
        events = self._events()
        events = [event for event in events if event['event'] != 'centrifuge_stop']
        evaluation = self.contract.evaluate_cycle(events, self._final())
        self.assertFalse(evaluation['passed'])
        self.assertIn('rotor_stopped_before_lid_open', evaluation['missing'])

    def test_a_stop_boolean_cannot_hide_motion_in_the_settle_window(self):
        events = self._events()
        stop = next(event for event in events if event['event'] == 'centrifuge_stop')
        stop['passed'] = True
        stop['settled'] = True
        stop['settle_samples'] = [
            {'sim_time_s': 1.0 + 0.1 * index, 'rotor_angle_deg': 300.0 + 10.0 * index}
            for index in range(6)]
        evaluation = self.contract.evaluate_cycle(events, self._final())
        self.assertFalse(evaluation['passed'])
        self.assertIn('rotor_stopped_before_lid_open', evaluation['missing'])
        self.assertFalse(evaluation['metrics']['stop_check']['settled'])

    def test_stop_after_the_lid_reopened_is_rejected(self):
        events = self._events()
        stop = next(event for event in events if event['event'] == 'centrifuge_stop')
        stop['sim_time_s'] = 1.65
        for index, sample in enumerate(stop['settle_samples']):
            sample['sim_time_s'] = 1.15 + 0.1 * index
        evaluation = self.contract.evaluate_cycle(events, self._final())
        self.assertFalse(evaluation['passed'])
        self.assertIn('rotor_stopped_before_lid_open', evaluation['missing'])

    def test_a_press_only_start_is_not_a_controlled_start_command(self):
        events = self._events()
        start = next(event for event in events if event['event'] == 'centrifuge_start')
        start.pop('start_input')
        start['press_error_m'] = 0.004
        evaluation = self.contract.evaluate_cycle(events, self._final())
        self.assertFalse(evaluation['passed'])
        self.assertIn('start_input_recorded', evaluation['missing'])

    def test_boolean_passed_flags_alone_do_not_satisfy_the_terminal_checks(self):
        events = self._events()
        for event in events:
            if event['event'] == 'centrifuge_load_gate':
                event['horizontal_m'] = 0.050
            if event['event'] == 'centrifuge_run_complete':
                event['duration_elapsed'] = True
                event['observed_s'] = 0.1
                event['requested_s'] = 3.0
        evaluation = self.contract.evaluate_cycle(events, self._final())
        self.assertFalse(evaluation['checks']['tube_loaded_in_rotor_slot'])
        self.assertFalse(evaluation['checks']['run_duration_elapsed'])
        self.assertFalse(evaluation['passed'])

    def test_post_close_load_measurement_does_not_break_the_cycle_order(self):
        events = self._events()
        events.insert(3, {'event': 'centrifuge_load_gate', 'object': 'tube_0',
                          'target': 'rotor_slot_front', 'phase': 'after_close',
                          'passed': True, 'sim_time_s': 0.8,
                          'horizontal_m': 0.0, 'vertical_m': 0.0, 'tilt_rad': 0.0})
        evaluation = self.contract.evaluate_cycle(events, self._final())
        self.assertTrue(evaluation['passed'], evaluation['missing'])
        self.assertEqual(evaluation['metrics']['load']['phase'], 'before_close')

    # ---------------------------------------------------------------- auditing
    def test_audit_accepts_a_complete_measured_cycle(self):
        with tempfile.TemporaryDirectory() as directory:
            run = self._recording(directory, self._events(), self._frames())
            checks, _metrics = self.contract.audit(run, run / 'raw', self._frames())
        self.assertTrue(checks and all(checks.values()), checks)

    def test_audit_rejects_a_recording_without_rotor_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            run = self._recording(directory, self._events(motion_event=False), self._frames())
            checks, metrics = self.contract.audit(run, run / 'raw', self._frames())
        self.assertFalse(checks['rotor_actually_ran'])
        self.assertFalse(all(checks.values()))

    def test_audit_rejects_a_tube_that_never_entered_the_rotor(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = self._frames(lambda _index, _rotor: TUBE_0_RACK)
            run = self._recording(directory, self._events(), frames)
            checks, _metrics = self.contract.audit(run, run / 'raw', frames)
        self.assertFalse(checks['raw_tube_loaded_in_rotor_slot'])
        self.assertFalse(all(checks.values()))

    def test_audit_rejects_motion_of_a_different_tube(self):
        def frames_with_other_tube():
            frames = self._frames()
            for index, frame in enumerate(frames):
                if 20 <= index < 40:
                    frame['objects']['World_Objects_tube_1_entity'] = {
                        'pose': _pose(0.33, -0.2025, 0.74)}
            return frames

        frames = frames_with_other_tube()
        with tempfile.TemporaryDirectory() as directory:
            run = self._recording(directory, self._events(), frames)
            checks, _metrics = self.contract.audit(run, run / 'raw', frames)
        self.assertFalse(checks['raw_only_specified_tube_moved'])
        self.assertFalse(all(checks.values()))

    # ------------------------------------------------------------- plan shape
    def test_plan_validates_and_recovery_is_seeded_by_measured_facts(self):
        contract = self.contract
        spec = contract.bind(_scene(), 'g2crsb90d')
        plan = json.loads((Path(__file__).resolve().parents[1] / 'tasks' /
                           TASK / SCENE_ID / 'prepared-plan.json').read_text())['plan']
        contract.validate_steps(plan, spec, {}, [])
        facts = ['released:tube_0', 'target:rotor_slot_front', 'target:rack_slot_front',
                 'centrifuge:loaded', 'centrifuge:closed', 'centrifuge:cycled',
                 'centrifuge:start_pressed', 'centrifuge:run_complete', 'centrifuge:open',
                 'centrifuge:reopened', 'centrifuge:returned']
        contract.validate_steps({'steps': [{'id': 's01', 'skill': 'verify_task',
                                            'parameters': {}}]}, spec, {}, facts)

    def test_plan_rejects_grasping_before_the_lid_is_open(self):
        spec = self.contract.bind(_scene(), 'g2crsb90d')
        with self.assertRaises(ValueError):
            self.contract.validate_steps(
                {'steps': [{'id': 's01', 'skill': 'grasp',
                            'parameters': {'object': 'tube_0', 'role': 'operator',
                                           'grasp_profile': 'topdown_box'}}]},
                spec, {}, [])

    def _steps(self, *skills):
        return {'steps': [{'id': f's{index:02d}', 'skill': skill, 'parameters': params}
                          for index, (skill, params) in enumerate(skills, start=1)]}

    def test_plan_rejects_returning_the_tube_before_the_requested_run(self):
        spec = self.contract.bind(_scene(), 'g2crsb90d')
        plan = self._steps(
            ('open_centrifuge_lid', {'object': 'centrifuge', 'role': 'operator'}),
            ('grasp', {'object': 'tube_0', 'role': 'operator', 'grasp_profile': 'topdown_box'}),
            ('move_held', {'object': 'tube_0', 'role': 'operator', 'target': 'rotor_slot_front'}),
            ('release', {'object': 'tube_0', 'role': 'operator', 'mode': 'gentle'}),
            ('close_centrifuge_lid', {'object': 'centrifuge', 'role': 'operator'}),
            ('open_centrifuge_lid', {'object': 'centrifuge', 'role': 'operator'}),
            ('move_held', {'object': 'tube_0', 'role': 'operator', 'target': 'rack_slot_front'}),
            ('release', {'object': 'tube_0', 'role': 'operator', 'mode': 'gentle'}),
            ('verify_task', {}),
        )
        with self.assertRaisesRegex(ValueError, 'Wait for the requested run'):
            self.contract.validate_steps(plan, spec, {}, [])

    def test_plan_rejects_opening_the_lid_before_the_run_is_stopped(self):
        spec = self.contract.bind(_scene(), 'g2crsb90d')
        plan = self._steps(
            ('open_centrifuge_lid', {'object': 'centrifuge', 'role': 'operator'}),
            ('grasp', {'object': 'tube_0', 'role': 'operator', 'grasp_profile': 'topdown_box'}),
            ('move_held', {'object': 'tube_0', 'role': 'operator', 'target': 'rotor_slot_front'}),
            ('release', {'object': 'tube_0', 'role': 'operator', 'mode': 'gentle'}),
            ('close_centrifuge_lid', {'object': 'centrifuge', 'role': 'operator'}),
            ('start_centrifuge', {'object': 'centrifuge', 'role': 'operator'}),
            ('open_centrifuge_lid', {'object': 'centrifuge', 'role': 'operator'}),
        )
        with self.assertRaisesRegex(ValueError, 'rotor stopped'):
            self.contract.validate_steps(plan, spec, {}, [])

    def test_plan_rejects_returning_the_tube_without_reopening_the_lid(self):
        spec = self.contract.bind(_scene(), 'g2crsb90d')
        plan = self._steps(
            ('open_centrifuge_lid', {'object': 'centrifuge', 'role': 'operator'}),
            ('grasp', {'object': 'tube_0', 'role': 'operator', 'grasp_profile': 'topdown_box'}),
            ('move_held', {'object': 'tube_0', 'role': 'operator', 'target': 'rotor_slot_front'}),
            ('release', {'object': 'tube_0', 'role': 'operator', 'mode': 'gentle'}),
            ('close_centrifuge_lid', {'object': 'centrifuge', 'role': 'operator'}),
            ('start_centrifuge', {'object': 'centrifuge', 'role': 'operator'}),
            ('wait_centrifuge', {'object': 'centrifuge', 'seconds': 3.0}),
            ('move_held', {'object': 'tube_0', 'role': 'operator', 'target': 'rack_slot_front'}),
            ('release', {'object': 'tube_0', 'role': 'operator', 'mode': 'gentle'}),
            ('verify_task', {}),
        )
        with self.assertRaisesRegex(ValueError, 'reopen the lid'):
            self.contract.validate_steps(plan, spec, {}, [])

    # ---------------------------------------- scene metadata with old fallback
    def test_rotor_slot_derives_from_scene_metadata_and_matches_legacy(self):
        scene = _scene()
        scene['centrifuge'] = {'rotor_center_local_m': [0.0, 0.190, 0.260],
                               'slot_radius_m': 0.055}
        slot = self.contract.rotor_slot_local(scene)
        np.testing.assert_allclose(slot, self.contract.ROTOR_WELL_LOCAL, atol=1e-9)
        scene['centrifuge']['rotor_center_local_m'] = [0.0, 0.400, 0.300]
        scene['centrifuge']['slot_radius_m'] = 0.100
        slot = self.contract.rotor_slot_local(scene)
        np.testing.assert_allclose(slot, [0.0, 0.300, 0.265], atol=1e-9)

    def test_explicit_slot_vectors_win_over_the_old_authored_slots(self):
        scene = _scene()
        scene['centrifuge'] = {'rotor_slot_local_m': [0.01, 0.02, 0.03],
                               'rack_slot_local_m': [-0.09, -0.05, 0.02]}
        rotor = self.contract.slot_pose(CENTRIFUGE, 'rotor_slot_front', scene)
        rack = self.contract.slot_pose(RACK, 'rack_slot_front', scene)
        np.testing.assert_allclose(rotor[:3, 3], [-0.07, -0.16, 0.76], atol=1e-9)
        np.testing.assert_allclose(rack[:3, 3], [0.21, -0.23, 0.75], atol=1e-9)

    def test_scene_without_metadata_uses_the_legacy_constants(self):
        scene = _scene()
        scene.pop('centrifuge')  # no metadata at all: the old authored fallback
        np.testing.assert_allclose(self.contract.rotor_slot_local(scene),
                                   self.contract.ROTOR_WELL_LOCAL, atol=1e-9)
        np.testing.assert_allclose(self.contract.rack_slot_local(scene),
                                   self.contract.RACK_SLOT_LOCAL, atol=1e-9)
        np.testing.assert_allclose(self.contract.rotor_center_local(scene),
                                   self.contract.ROTOR_LOCAL, atol=1e-9)
        np.testing.assert_allclose(self.contract.rotor_slot_local(None),
                                   self.contract.ROTOR_WELL_LOCAL, atol=1e-9)

    def test_rotor_capture_uses_the_measured_metadata_centre(self):
        scene = _scene()
        scene['centrifuge'] = {'rotor_center_local_m': [0.0, 0.400, 0.300]}
        centre = _pose(-0.08, 0.22, 1.03)   # CENTRIFUGE @ [0, 0.400, 0.300]
        self.assertTrue(self.contract.in_rotor(centre, CENTRIFUGE, scene))
        old = _pose(-0.08, 0.01, 0.99)      # the legacy centre, 0.21 m away
        self.assertFalse(self.contract.in_rotor(old, CENTRIFUGE, scene))

    # ------------------------------------------------------ angle wrap-around
    def test_rotor_rotation_unwraps_across_the_native_180_degree_wrap(self):
        samples = [{'sim_time_s': 0.0, 'rotor_angle_deg': 170.0},
                   {'sim_time_s': 0.1, 'rotor_angle_deg': -175.0},
                   {'sim_time_s': 0.2, 'rotor_angle_deg': -160.0}]
        motion = self.contract.rotor_motion(samples, 160.0)
        self.assertTrue(motion['observable'])
        self.assertAlmostEqual(motion['observed_rotation_deg'], 40.0, places=6)
        self.assertTrue(motion['passed'])

    def test_stationary_samples_are_not_inflated_by_the_wrap(self):
        samples = [{'sim_time_s': 0.1 * index, 'rotor_angle_deg': angle}
                   for index, angle in enumerate([179.90, 179.95, -179.99, -179.94, -179.90])]
        window = self.contract.rotor_window(samples)
        self.assertTrue(window['settled'], window)
        self.assertLess(window['span_deg'], 0.25)

    def test_start_rotation_across_the_wrap_is_measured(self):
        event = {'start_input': self.contract.START_INPUT, 'physical_button_pressed': False,
                 'command_success': True, 'lid_angle_deg': 0.1,
                 'start_samples': [{'sim_time_s': 0.0, 'rotor_angle_deg': 170.0},
                                   {'sim_time_s': 0.1, 'rotor_angle_deg': -175.0}]}
        check = self.contract.start_evidence(event)
        self.assertTrue(check['passed'], check)
        self.assertAlmostEqual(check['observed_rotation_deg'], 15.0, places=6)

    def test_lid_open_threshold_follows_scene_metadata(self):
        scene = {'centrifuge': {'lid_open_deg': 120.0}}
        events = self._events()
        for event in events:
            if event['event'] == 'centrifuge_lid' and event['mode'] == 'open':
                event['angle_deg'] = -115.0
        final = self._final()
        final['lid_angle_deg'] = -115.0
        self.assertTrue(self.contract.evaluate_cycle(events, final, scene)['passed'])
        for event in events:
            if event['event'] == 'centrifuge_lid' and event['mode'] == 'open':
                event['angle_deg'] = -105.0
        final['lid_angle_deg'] = -105.0
        self.assertFalse(self.contract.evaluate_cycle(events, final, scene)['passed'])


if __name__ == '__main__':
    unittest.main()

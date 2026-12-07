"""The fixed-base control changes exactly one physical constraint.

These tests exercise the local preparation used for t6 against read-only copies
of the frozen t5 run.  They do not start the simulator and do not touch the
server.
"""

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prepare_centrifuge_fixed_base import (
    DEFAULT_ASSETS,
    DEFAULT_CANONICAL_SCENE,
    DEFAULT_SOURCE,
    KINEMATIC_ATTRIBUTE,
    prepare,
)
from scene_contract import read_json, verify_manifest

REPO = Path(__file__).resolve().parents[1]
SCENE_ID = 'centrifuge-base-pinned'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CentrifugeFixedBasePreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.scene = self.root / 'scene'
        self.plan = self.root / 'plan.json'
        self.verification_path = self.root / 'verification.json'
        self.result = prepare(DEFAULT_SOURCE, self.scene, self.plan, SCENE_ID,
                              assets=DEFAULT_ASSETS,
                              canonical_scene=DEFAULT_CANONICAL_SCENE,
                              verification_output=self.verification_path)

    def tearDown(self):
        self.temporary.cleanup()

    # ------------------------------------------------------------------ scene
    def test_the_only_scene_change_is_the_kinematic_base_block(self):
        canonical = DEFAULT_CANONICAL_SCENE.read_text(encoding='utf-8')
        prepared = (self.scene / 'scene.usda').read_text(encoding='utf-8')
        block = '\n'.join(self.result['change']['block']) + '\n'
        self.assertEqual(prepared.replace(block, '', 1), canonical)
        self.assertEqual(prepared.count(KINEMATIC_ATTRIBUTE), 1)
        self.assertIn('over "entity"', block)
        # Joints live in the unchanged shared asset layer, never in the scene.
        self.assertNotIn('lid_joint', prepared)
        self.assertNotIn('rotor_joint', prepared)
        # No second constraint or joint was authored.
        self.assertNotIn('FixedJoint', prepared)
        self.assertEqual(prepared.count('over "entity"'), 1)

    def test_the_frozen_t5_scene_is_the_pre_rewrite_canonical_scene(self):
        frozen = (DEFAULT_SOURCE / 'scene.usda').read_text(encoding='utf-8')
        normalized = frozen.replace(
            '/data/by/genie_sim/chemlab-native-complete/GenieSimAssets/',
            '/data/by/genie_sim/project-root/GenieSimAssets/')
        self.assertEqual(normalized, DEFAULT_CANONICAL_SCENE.read_text(encoding='utf-8'))
        self.assertTrue(self.result['source']['canonical_scene_checked'])

    def test_scene_info_changes_only_the_scene_id(self):
        source = read_json(DEFAULT_SOURCE / 'scene_info.json')
        prepared = read_json(self.scene / 'scene_info.json')
        self.assertEqual(prepared, dict(source, scene_id=SCENE_ID))
        self.assertEqual(prepared['layout'], source['layout'])
        self.assertEqual(prepared['centrifuge'], source['centrifuge'])
        self.assertEqual(prepared['official_instruction'], source['official_instruction'])

    def test_task_info_is_byte_identical(self):
        self.assertEqual((self.scene / 'task_info.json').read_bytes(),
                         (DEFAULT_SOURCE / 'task_info.json').read_bytes())
        self.assertEqual(read_json(self.scene / 'task_info.json')['backend'], 'cpu')

    # ------------------------------------------------------------------- plan
    def test_plan_rebinds_only_the_scene_id(self):
        source = read_json(DEFAULT_SOURCE / 'prepared-plan.json')
        prepared = read_json(self.plan)
        self.assertIs(prepared['validated'], True)
        self.assertEqual(json.loads(prepared['raw_response']), prepared['plan'])
        self.assertEqual(prepared['instruction'], source['instruction'])
        self.assertEqual(prepared['model'], source['model'])
        self.assertEqual(prepared['receipt'], source['receipt'])
        self.assertEqual(prepared['plan']['scene_id'], SCENE_ID)
        self.assertEqual(prepared['plan']['steps'], source['plan']['steps'])
        self.assertEqual(prepared['plan']['role_bindings'], source['plan']['role_bindings'])
        reverted = json.loads(json.dumps(prepared['plan']))
        reverted['scene_id'] = '0'
        self.assertEqual(reverted, source['plan'])
        self.assertEqual(
            prepared['plan_sha256'],
            hashlib.sha256(json.dumps(prepared['plan'], sort_keys=True).encode()).hexdigest())
        self.assertNotEqual(prepared['plan_sha256'], source['plan_sha256'])
        self.assertEqual(prepared['derivation']['source_plan_sha256'], source['plan_sha256'])
        self.assertEqual(prepared['derivation']['source_prepared_plan_sha256'],
                         _sha(DEFAULT_SOURCE / 'prepared-plan.json'))

    def test_plan_passes_the_runtime_contract_for_the_new_scene(self):
        from robot_adapters import load_robot
        from skill_registry import validate_plan
        from task_geometry import task_spec
        from task_plugins import load as load_plugin

        prepared = read_json(self.plan)
        previous = os.environ.get('GENIE_RUN_SOURCE')
        os.environ['GENIE_RUN_SOURCE'] = str(DEFAULT_SOURCE)
        try:
            adapter = load_robot('g2crsb90d')
            spec = task_spec(read_json(self.scene / 'scene_info.json'), 'g2crsb90d')
            self.assertEqual(spec['scene_id'], SCENE_ID)
            validate_plan(prepared['plan'], spec, adapter)
            load_plugin('centrifuge_cycle').validate_steps(prepared['plan'], spec, {}, [])
        finally:
            if previous is None:
                os.environ.pop('GENIE_RUN_SOURCE', None)
            else:
                os.environ['GENIE_RUN_SOURCE'] = previous

    def test_a_plan_still_bound_to_scene_zero_is_rejected(self):
        from robot_adapters import load_robot
        from skill_registry import validate_plan
        from task_geometry import task_spec

        plan = read_json(self.plan)['plan']
        plan['scene_id'] = '0'
        previous = os.environ.get('GENIE_RUN_SOURCE')
        os.environ['GENIE_RUN_SOURCE'] = str(DEFAULT_SOURCE)
        try:
            adapter = load_robot('g2crsb90d')
            spec = task_spec(read_json(self.scene / 'scene_info.json'), 'g2crsb90d')
            with self.assertRaises(ValueError):
                validate_plan(plan, spec, adapter)
        finally:
            if previous is None:
                os.environ.pop('GENIE_RUN_SOURCE', None)
            else:
                os.environ['GENIE_RUN_SOURCE'] = previous

    # --------------------------------------------------------------- manifest
    def test_manifest_passes_the_existing_verifier(self):
        manifest = verify_manifest(self.scene, DEFAULT_ASSETS)
        self.assertEqual(manifest['content_sha256'], self.result['scene_sha256'])
        self.assertEqual(set(manifest['files']), {'scene.usda', 'scene_info.json', 'task_info.json'})
        identity = read_json(DEFAULT_SOURCE / 'asset-identity.json')
        self.assertEqual(manifest['asset_release_sha256'], identity['asset_release_sha256'])
        self.assertEqual(manifest['asset_dependencies'], identity['asset_dependencies'])
        for name, digest in manifest['files'].items():
            self.assertEqual(digest, _sha(self.scene / name))

    def test_manifest_asset_identity_matches_the_t5_launch_receipt(self):
        launch = read_json(DEFAULT_SOURCE / 'launch.json')
        identity = read_json(DEFAULT_SOURCE / 'asset-identity.json')
        self.assertEqual(launch['seed'], 1772436200)
        self.assertEqual(launch['physics_backend'], 'cpu')
        self.assertEqual(launch['asset_release']['receipt_sha256'],
                         identity['asset_release_sha256'])
        self.assertEqual(launch['source_sha256']['prepared-plan.json'],
                         _sha(DEFAULT_SOURCE / 'prepared-plan.json'))

    def test_tampering_with_the_scene_fails_verification(self):
        path = self.scene / 'scene.usda'
        path.write_bytes(path.read_bytes().replace(b'kinematicEnabled = true',
                                                   b'kinematicEnabled = false'))
        with self.assertRaises(ValueError):
            verify_manifest(self.scene, DEFAULT_ASSETS)

    def test_preparation_refuses_to_overwrite(self):
        with self.assertRaises(FileExistsError):
            prepare(DEFAULT_SOURCE, self.scene, self.plan, SCENE_ID,
                    assets=DEFAULT_ASSETS, canonical_scene=DEFAULT_CANONICAL_SCENE,
                    verification_output=self.root / 'other.json')

    # -------------------------------------------------------------- provenance
    def test_t5_provenance_reproduces_the_observed_base_drift(self):
        provenance = read_json(DEFAULT_SOURCE / 'provenance.json')
        rounds = provenance['observed_s01_rounds']
        self.assertEqual(len(rounds), 2)
        self.assertAlmostEqual(rounds[0]['first_attempt_error_m'], 0.025087595182509498)
        self.assertAlmostEqual(rounds[0]['offset_from_authored_base_m'], 0.11714414173426901)
        self.assertAlmostEqual(rounds[1]['base_delta_from_previous_m'], 0.0842812238502506)
        for row in rounds:
            for actual, expected in zip(row['base_frame_m'],
                                        [row['target_m'][0], row['target_m'][1] - 0.004,
                                         row['target_m'][2] - 0.311]):
                self.assertAlmostEqual(actual, expected)
        for name, digest in provenance['files'].items():
            self.assertEqual(_sha(DEFAULT_SOURCE / name), digest)


if __name__ == '__main__':
    unittest.main()

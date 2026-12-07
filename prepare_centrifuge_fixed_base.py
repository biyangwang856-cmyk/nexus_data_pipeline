"""Prepare a fixed-base control scene for the HERMLE centrifuge task.

The t5 run (`collection-runs/centrifuge-cycle-t5`) failed at S01 with a 25.1 mm
lid-contact error, and the measured centrifuge base moved 84.3 mm between the
first two S01 rounds.  This tool builds the minimal matched control: the *same*
scene, plan, seed and assets, with a single scene-layer constraint added to the
centrifuge base.

The only authored change in the new scene is

    over "entity"
    {
        bool physics:kinematicEnabled = true
    }

on `/World/Objects/centrifuge/entity`.  The shared asset layer (including
`lid_joint` and `rotor_joint`), the scene layout, the authored centrifuge
position, `task_info.json`, the plan steps and every other object are unchanged.

Why `kinematicEnabled` and not a world-anchored `UsdPhysics.FixedJoint`:
t5's first S01 handle target already implies a base frame 117.1 mm from the
authored scene pose, before any lid contact.  The runtime therefore places or
resets the base after the scene is authored.  A `FixedJoint` created from the
authored world transform would pull the body back to that anchor when the
constraint is created (pose snap-back).  A kinematic rigid body accepts the pose
the loader gives it and then cannot be pushed by contact, while the parented
revolute lid/rotor joints keep working.  This is the same "stationary body"
pattern used for the hinge fixture support (`hinge_fixture.py`).

Outputs (all under the local repository, nothing is written to the server):

    jobs/<scene_id>/scene.usda
    jobs/<scene_id>/scene_info.json
    jobs/<scene_id>/task_info.json
    jobs/<scene_id>/scene-manifest.json
    jobs/<scene_id>.prepared-plan.json
    jobs/<scene_id>.verification.json

`jobs/` is git-ignored.  Deploy the directory under the server's
`GENIE_PROJECT_ROOT/jobs/` and launch collection_control.py with
`--scene-directory`/`--scene-sha256`/`--prepared-plan` (see the handoff doc).
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

from scene_contract import SCENE_FILES, content_id, read_json, verify_manifest, write_manifest

REPO = Path(__file__).resolve().parent
TASK = 'centrifuge_cycle'
TASK_DIRECTORY = 'g2crsb90d_finemanip_' + TASK
T5_RUN = '/data/by/genie_sim/collection-runs/centrifuge-cycle-t5'
T5_SCENE = T5_RUN + '/tasks/' + TASK_DIRECTORY + '/0'
RESOLVED_ASSET_ROOT = '/data/by/genie_sim/project-root/GenieSimAssets'
RUNTIME_ASSET_ROOT = '/data/by/genie_sim/chemlab-native-complete/GenieSimAssets'

DEFAULT_SOURCE = REPO / 'fixtures/centrifuge-cycle-t5'
DEFAULT_ASSETS = REPO / 'fixtures/GenieSimAssets'
DEFAULT_CANONICAL_SCENE = REPO / 'tasks' / TASK_DIRECTORY / '0' / 'scene.usda'
DEFAULT_SCENE_ID = 'centrifuge-base-pinned'

CENTRIFUGE_PRIM = '/World/Objects/centrifuge'
CENTRIFUGE_ENTITY = CENTRIFUGE_PRIM + '/entity'
CENTRIFUGE_DECL = 'def Xform "centrifuge" ('
KINEMATIC_ATTRIBUTE = 'bool physics:kinematicEnabled = true'
OLD_SCENE_ID_TOKEN = b'"scene_id": "0"'


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def repo_relative(path):
    """Stable, machine-independent label for a fixture kept inside the repository."""
    try:
        return Path(path).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(path).name


def normalized_scene_text(raw):
    """Undo the runtime `change_payload` rewrite so the source is canonical.

    t5 copied the task scene from the project root, then the container rewrote
    every payload prefix to the `SIM_ASSETS` path.  For t5 that path was the
    `chemlab-native-complete/GenieSimAssets` symlink; a prepared scene resolves
    `SIM_ASSETS` to the symlink target instead.  Normalizing to the resolved
    root makes the executed scene byte-identical to the verified scene.
    """
    text = raw.decode('utf-8')
    if RUNTIME_ASSET_ROOT in text:
        text = text.replace(RUNTIME_ASSET_ROOT, RESOLVED_ASSET_ROOT)
    if RUNTIME_ASSET_ROOT in text:
        raise ValueError('runtime asset prefix still present after normalization')
    return text


def _block_span(text, declaration):
    start = text.index(declaration)
    brace = text.index('{', start)
    depth = 0
    for index in range(brace, len(text)):
        if text[index] == '{':
            depth += 1
        elif text[index] == '}':
            depth -= 1
            if depth == 0:
                return start, brace, index
    raise ValueError('unbalanced braces around ' + declaration)


def add_kinematic_override(text):
    """Insert the single base constraint; return (new_text, inserted_block)."""
    start, _brace, close = _block_span(text, CENTRIFUGE_DECL)
    if 'kinematicEnabled' in text[start:close + 1]:
        raise ValueError('centrifuge already has a kinematic override')
    line_start = text.rfind('\n', 0, close) + 1
    indent = text[line_start:close]
    if indent.strip():
        raise ValueError('unexpected text before the centrifuge closing brace')
    child = indent + '    '
    block = (child + 'over "entity"\n' + child + '{\n' + child + '    ' + KINEMATIC_ATTRIBUTE
             + '\n' + child + '}\n')
    new_text = text[:line_start] + block + text[line_start:]
    if new_text.replace(block, '', 1) != text:
        raise ValueError('kinematic block is not a unique insertion')
    if text[start:close + 1].count('over "entity"'):
        raise ValueError('an entity override already exists')
    return new_text, block


def rebind_scene_info(raw, scene_id):
    """Change only the scene id in scene_info.json, preserving all other bytes."""
    if raw.count(OLD_SCENE_ID_TOKEN) != 1:
        raise ValueError('expected exactly one authored scene_id token')
    new_raw = raw.replace(OLD_SCENE_ID_TOKEN, ('"scene_id": "' + scene_id + '"').encode(), 1)
    before, after = json.loads(raw), json.loads(new_raw)
    expected = dict(before)
    expected['scene_id'] = scene_id
    if after != expected:
        raise ValueError('scene_info changed beyond scene_id')
    if after.get('task_template') != TASK:
        raise ValueError('source scene is not the centrifuge task')
    if not isinstance(after.get('centrifuge'), dict):
        raise ValueError('source scene lacks the centrifuge geometry block')
    return new_raw, after


def rebind_plan(archive, scene_id, source):
    """Return (new archive, new plan); only plan.scene_id and its hashes change."""
    if archive.get('validated') is not True:
        raise ValueError('source plan is not validated')
    plan = archive['plan']
    if json.loads(archive['raw_response']) != plan:
        raise ValueError('source raw_response differs from the plan')
    if sha256_bytes(json.dumps(plan, sort_keys=True).encode()) != archive['plan_sha256']:
        raise ValueError('source plan digest does not match the plan content')
    if plan.get('task_id') != TASK or plan.get('robot_id') != 'g2crsb90d':
        raise ValueError('source plan belongs to another task or robot')
    if plan.get('scene_id') != '0':
        raise ValueError('source plan is not bound to scene 0')
    if plan.get('scene_id') == scene_id:
        raise ValueError('new scene id must differ from the frozen scene id')

    new_plan = copy.deepcopy(plan)
    new_plan['scene_id'] = scene_id
    reverted = copy.deepcopy(new_plan)
    reverted['scene_id'] = plan['scene_id']
    if reverted != plan:
        raise ValueError('plan changed beyond scene_id')

    new_archive = dict(archive)
    new_archive['plan'] = new_plan
    # Keep the same serialization style as the hand-authored t5 archive.
    new_archive['raw_response'] = json.dumps(new_plan)
    new_archive['plan_sha256'] = sha256_bytes(json.dumps(new_plan, sort_keys=True).encode())
    new_archive['derivation'] = {
        'source_run': T5_RUN,
        'source_scene': T5_SCENE,
        'source_prepared_plan_sha256': sha256_file(Path(source) / 'prepared-plan.json'),
        'source_plan_sha256': archive['plan_sha256'],
        'source_scene_id': '0',
        'scene_id': scene_id,
        'change': 'scene_id field only; steps, parameters, instruction and role bindings are unchanged',
        'model': archive.get('model'),
        'note': 'No LLM response was generated for this rebinding; the plan remains the t5 hand-authored plan.',
    }
    return new_archive, new_plan


def _check_assets(assets, identity):
    for relative, expected in identity['asset_dependencies'].items():
        path = Path(assets) / relative
        if not path.is_file():
            raise FileNotFoundError('asset fixture missing: ' + str(path))
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError('asset fixture changed: ' + relative)
    if sha256_file(Path(assets) / '.geniesim-assets.json') != identity['asset_release_sha256']:
        raise ValueError('asset release receipt changed')


def _validate_plan_locally(plan, scene, source):
    """Run the runtime plan contract against the new scene in a temporary env."""
    previous = os.environ.get('GENIE_RUN_SOURCE')
    os.environ['GENIE_RUN_SOURCE'] = str(source)
    try:
        from robot_adapters import load_robot
        from skill_registry import validate_plan
        from task_geometry import task_spec
        from task_plugins import load as load_plugin

        adapter = load_robot('g2crsb90d')
        spec = task_spec(scene, 'g2crsb90d')
        validate_plan(plan, spec, adapter)
        load_plugin(TASK).validate_steps(plan, spec, {}, [])
        return spec
    finally:
        if previous is None:
            os.environ.pop('GENIE_RUN_SOURCE', None)
        else:
            os.environ['GENIE_RUN_SOURCE'] = previous


def prepare(source, output, plan_output, scene_id, *, assets=DEFAULT_ASSETS,
            canonical_scene=DEFAULT_CANONICAL_SCENE, verification_output=None):
    source, output, plan_output = Path(source), Path(output), Path(plan_output)
    assets = Path(assets)
    verification_output = (Path(verification_output) if verification_output
                           else plan_output.parent / (scene_id + '.verification.json'))
    for path in (output, plan_output, verification_output):
        if path.exists():
            raise FileExistsError('refusing to overwrite ' + str(path))
    if not source.is_dir():
        raise FileNotFoundError('missing frozen t5 fixture: ' + str(source))

    identity = read_json(source / 'asset-identity.json')
    _check_assets(assets, identity)

    raw_scene = (source / 'scene.usda').read_bytes()
    canonical_text = normalized_scene_text(raw_scene)
    canonical_checked = False
    if canonical_scene and Path(canonical_scene).is_file():
        if canonical_text.encode('utf-8') != Path(canonical_scene).read_bytes():
            raise ValueError('t5 frozen scene does not match the canonical task scene')
        canonical_checked = True

    scene_text, block = add_kinematic_override(canonical_text)

    scene_info_raw, scene_info = rebind_scene_info((source / 'scene_info.json').read_bytes(), scene_id)
    task_info_raw = (source / 'task_info.json').read_bytes()
    task_info = json.loads(task_info_raw)
    if task_info.get('backend') != 'cpu':
        raise ValueError('t5 task profile is not the cpu backend')

    archive = read_json(source / 'prepared-plan.json')
    new_archive, new_plan = rebind_plan(archive, scene_id, source)

    spec = _validate_plan_locally(new_plan, scene_info, source)

    output.mkdir(parents=True)
    (output / 'scene.usda').write_bytes(scene_text.encode('utf-8'))
    (output / 'scene_info.json').write_bytes(scene_info_raw)
    (output / 'task_info.json').write_bytes(task_info_raw)

    source_record = {
        'frozen_source_run': T5_RUN,
        'frozen_source_scene': T5_SCENE,
        'fixture_source': repo_relative(source),
        'derivation': 'copied from the frozen t5 scene; runtime payload-path rewrite '
                      'normalized back to the resolved asset root',
        'authored_change': 'scene-layer physics:kinematicEnabled=true on ' + CENTRIFUGE_ENTITY,
        'unchanged': ['scene layout', 'authored centrifuge pose', 'centrifuge lid_joint',
                      'centrifuge rotor_joint', 'shared GenieSimAssets', 'task_info.json',
                      'plan steps and parameters'],
        'seed': 1772436200,
        'scene_id_source': '0',
        'scene_id_output': scene_id,
        'canonical_scene_checked': canonical_checked,
    }
    dependency_paths = [assets / relative for relative in identity['asset_dependencies']]
    manifest = write_manifest(output, dependency_paths, mode='existing',
                              source=source_record, asset_root=assets)
    verified = verify_manifest(output, assets)
    if verified['content_sha256'] != manifest['content_sha256']:
        raise ValueError('manifest verification disagrees with preparation')

    plan_text = json.dumps(new_archive, ensure_ascii=False, indent=2) + '\n'
    plan_output.parent.mkdir(parents=True, exist_ok=True)
    plan_output.write_text(plan_text, encoding='utf-8')

    # ---- independent checks on the written artifacts -----------------------
    written_scene = (output / 'scene.usda').read_text(encoding='utf-8')
    checks = {
        'frozen_scene_matches_canonical_task_scene': canonical_checked,
        'scene_change_is_one_kinematic_block': written_scene.replace(block, '', 1) == canonical_text,
        'kinematic_attribute_appears_once': written_scene.count(KINEMATIC_ATTRIBUTE) == 1,
        'kinematic_override_targets_entity': block.strip().startswith('over "entity"'),
        'scene_layer_authors_no_joints': ('lid_joint' not in written_scene
                                          and 'rotor_joint' not in written_scene),
        'scene_info_change_is_scene_id_only': (
            json.loads(scene_info_raw) == dict(json.loads((source / 'scene_info.json').read_bytes()),
                                                scene_id=scene_id)),
        'task_info_byte_identical': (output / 'task_info.json').read_bytes() == task_info_raw,
        'plan_change_is_scene_id_only': (
            {**new_plan, 'scene_id': '0'} == json.loads(json.dumps(
                read_json(source / 'prepared-plan.json')['plan']))),
        'plan_raw_response_matches_plan': json.loads(new_archive['raw_response']) == new_plan,
        'plan_digest_recomputed': (
            sha256_bytes(json.dumps(new_plan, sort_keys=True).encode())
            == new_archive['plan_sha256']),
        'plan_validated_against_new_scene': spec['scene_id'] == scene_id,
        'scene_manifest_verified': True,
    }
    if not all(checks.values()):
        raise ValueError('prepared artifact checks failed: '
                         + ', '.join(name for name, value in checks.items() if not value))

    verification = {
        'scene_id': scene_id,
        'task': TASK_DIRECTORY,
        'scene_directory': str(output),
        'scene_sha256': manifest['content_sha256'],
        'prepared_plan': str(plan_output),
        'prepared_plan_sha256': sha256_file(plan_output),
        'plan_sha256': new_archive['plan_sha256'],
        'source_plan_sha256': read_json(source / 'prepared-plan.json')['plan_sha256'],
        'seed': 1772436200,
        'physics_backend': 'cpu',
        'asset_identity': {
            'asset_release_sha256': identity['asset_release_sha256'],
            'asset_dependencies': identity['asset_dependencies'],
        },
        'scene_manifest': str(output / 'scene-manifest.json'),
        'manifest_files': manifest['files'],
        'manifest_asset_dependencies': manifest['asset_dependencies'],
        'change': {
            'prim': CENTRIFUGE_ENTITY,
            'attribute': KINEMATIC_ATTRIBUTE,
            'block': block.splitlines(),
            'reason': 'kinematicEnabled keeps the loader-assigned base pose and prevents contact drift; '
                      'a world-anchored FixedJoint would snap the base back to the authored pose',
        },
        'checks': checks,
        'source': source_record,
    }
    verification_output.parent.mkdir(parents=True, exist_ok=True)
    verification_output.write_text(json.dumps(verification, ensure_ascii=False, indent=2) + '\n',
                                   encoding='utf-8')
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE,
                        help='frozen t5 fixture (read-only copies)')
    parser.add_argument('--output', type=Path, default=REPO / 'jobs' / DEFAULT_SCENE_ID)
    parser.add_argument('--plan-output', type=Path,
                        default=REPO / 'jobs' / (DEFAULT_SCENE_ID + '.prepared-plan.json'))
    parser.add_argument('--verification-output', type=Path)
    parser.add_argument('--scene-id', default=DEFAULT_SCENE_ID)
    parser.add_argument('--assets', type=Path, default=DEFAULT_ASSETS,
                        help='local read-only copy of the shared GenieSimAssets dependencies')
    parser.add_argument('--canonical-scene', type=Path, default=DEFAULT_CANONICAL_SCENE,
                        help='the pre-rewrite canonical task scene (optional cross-check)')
    args = parser.parse_args()
    result = prepare(args.source, args.output, args.plan_output, args.scene_id,
                     assets=args.assets, canonical_scene=args.canonical_scene,
                     verification_output=args.verification_output)
    print(json.dumps({'scene_id': result['scene_id'],
                      'scene_directory': result['scene_directory'],
                      'scene_sha256': result['scene_sha256'],
                      'prepared_plan': result['prepared_plan'],
                      'prepared_plan_sha256': result['prepared_plan_sha256'],
                      'plan_sha256': result['plan_sha256'],
                      'checks': result['checks']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

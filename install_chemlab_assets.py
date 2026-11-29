"""Import the two ChemLab balance assets into a GenieSimAssets catalog."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


TASK = 'weigh_medicine_vial'
TASK_DIRECTORY = 'g2crsb90d_finemanip_' + TASK
MODELS = {
    '0': ('xpr', 'chemlab_mt_xpr204e', 'METTLER TOLEDO XPR204E', 'door_top', (-0.2, 0.06, 0.73)),
    '1': ('px', 'chemlab_ohaus_px224e', 'OHAUS PX224/E', 'door_left', (0.0, 0.06, 0.73)),
}
VIAL = 'chemlab_medicine_vial'


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def stage_at(path, root):
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def copy_prim(source, original, stage, target):
    if not Sdf.CopySpec(source, Sdf.Path(original), stage.GetRootLayer(), Sdf.Path(target)):
        raise ValueError(f'Cannot copy required asset prim {original}')
    return stage.GetPrimAtPath(target)


def translate(prim, xyz):
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, 'chemlab').Set(Gf.Vec3d(*xyz))


def bounds(stage, prim):
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    return {'min': list(box.GetMin()), 'max': list(box.GetMax())}


def register(root, asset_id, model, stage, bbox, *, mass=None):
    url = f'objects/chemlab/{asset_id}/Aligned.usda'
    directory = root / 'objects' / 'chemlab' / asset_id
    size = [hi - lo for lo, hi in zip(bbox['min'], bbox['max'])]
    center = [(hi + lo) / 2 for lo, hi in zip(bbox['min'], bbox['max'])]
    shape = {'name': 'bbox', 'position': center, 'quaternion': [1., 0., 0., 0.],
             'scale': [1., 1., 1.], 'size': size, 'type': 'cube'}
    item = {'id': asset_id, 'size': size, 'url': url, 'shapes': [shape],
            'up_axis': 'z', 'has_articulation': False}
    if mass is not None:
        item['weight'] = mass
    (directory / 'item.py').write_text(repr(item) + '\n', encoding='utf-8')
    description = {'name': model, 'semantic_name': [model], 'unit': 'm', 'dimensions': size,
                   'description': f'{model} with its physical manipulation geometry. Source: ChemLab task asset package.'}
    (directory / 'description.py').write_text(repr(description) + '\n', encoding='utf-8')
    write(directory / 'object_parameters.json', {'id': asset_id, 'units': 'm', 'bounds': bbox})
    stage.GetRootLayer().Save()


def install_model(bundle, root, recipe):
    short, asset_id, model, door, origin = recipe
    source = Sdf.Layer.FindOrOpen(str(bundle / 'evidence' / short / 'scene.usda'))
    directory = root / 'objects' / 'chemlab' / asset_id
    directory.mkdir(parents=True)
    stage = stage_at(directory / 'Aligned.usda', '/Asset')
    entity = copy_prim(source, '/World/Balance', stage, '/Asset/entity')
    translate(entity, (0., 0., 0.))
    body = UsdGeom.Xform.Define(stage, '/Asset/entity/body').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(True)
    pan = copy_prim(source, '/World/Pan', stage, '/Asset/entity/Pan')
    pan_xyz = (0., 0.01825 if short == 'xpr' else 0.022, 0.110)
    translate(pan, pan_xyz)
    copy_prim(source, '/World/DoorSlide', stage, '/Asset/entity/DoorSlide')
    slide = UsdPhysics.PrismaticJoint.Get(stage, '/Asset/entity/DoorSlide')
    slide.CreateBody0Rel().SetTargets([body.GetPath()])
    slide.CreateBody1Rel().SetTargets([Sdf.Path(f'/Asset/entity/{door}')])
    slide.CreateLocalPos0Attr().Set(Gf.Vec3f(0.))
    slide.CreateLocalPos1Attr().Set(Gf.Vec3f(0.))
    handle = next(prim for prim in stage.GetPrimAtPath(f'/Asset/entity/{door}').GetChildren()
                  if prim.GetName().endswith('__handle_collider'))
    handle_xyz = list(UsdGeom.Xformable(handle).ComputeLocalToWorldTransform(0).ExtractTranslation())
    contract = 'asset.contract.json' if short == 'xpr' else 'px224e_asset.contract.json'
    shutil.copyfile(bundle / 'assets' / contract, directory / 'chemlab_source_contract.json')
    shutil.copyfile(bundle / 'assets/robot_door_asset_sources.json', directory / 'provenance.json')
    (directory / 'ATTRIBUTION.txt').write_text('ChemLab-Assets, MBZUAI. Asset license CC BY-NC 4.0. https://mbzuai-nlp.github.io/ChemLab-Assets/\n', encoding='utf-8')
    bbox = bounds(stage, entity)
    register(root, asset_id, model, stage, bbox)
    return {'usd': asset_id, 'bbox': bbox, 'door': door, 'handle_local_m': handle_xyz, 'pan_local_m': pan_xyz,
            'entry': 'top' if short == 'xpr' else 'side', 'origin': origin}


def install_vial(bundle, root):
    source = Sdf.Layer.FindOrOpen(str(bundle / 'evidence/xpr/scene.usda'))
    directory = root / 'objects' / 'chemlab' / VIAL
    directory.mkdir(parents=True)
    stage = stage_at(directory / 'Aligned.usda', '/Asset')
    entity = copy_prim(source, '/World/Specimen', stage, '/Asset/entity')
    translate(entity, (0., 0., 0.))
    bbox = bounds(stage, entity)
    register(root, VIAL, '80 g medicine vial', stage, bbox, mass=0.08)
    return bbox


def scene_files(project, bundle, root, installed, vial_bbox):
    task_root = project / 'tasks' / TASK_DIRECTORY
    task_root.mkdir(parents=True)
    template = json.loads((project / 'tasks/g2crsb90d_finemanip_phone_packaging/task_info.json').read_text())
    pose = json.loads((bundle / 'source/xpr/g2_initial.json').read_text())
    pose.update(idx01_body_joint1=-0.65, idx02_body_joint2=1.1, idx03_body_joint3=-0.2)
    template['robot']['init_arm_pose'].update(pose)
    template['robot']['robot_init_pose'] = {'position': [-0.690281, -0.000239, 0.], 'quaternion': [1., 0., 0., 0.]}
    template['task_name'] = TASK_DIRECTORY
    template['backend'] = 'gpu'
    write(task_root / 'task_info.json', template)
    (task_root / 'data_gen.py').write_text('from collection_programs import execute_task\n', encoding='utf-8')
    for scene_id, balance in installed.items():
        short, _, model, _, origin = MODELS[scene_id]
        directory = task_root / scene_id
        directory.mkdir()
        stage = stage_at(directory / 'scene.usda', '/World')
        stage.DefinePrim('/World/Objects', 'Scope')
        source = Sdf.Layer.FindOrOpen(str(bundle / 'evidence' / short / 'scene.usda'))
        for name in ('Table', 'Light'):
            if source.GetPrimAtPath(f'/World/{name}'):
                copy_prim(source, f'/World/{name}', stage, f'/World/{name}')
        layout = {}
        for instance, asset, position, bbox in [('balance', balance['usd'], origin, balance['bbox']),
                ('medicine_vial', VIAL, (0., -0.15 if short == 'xpr' else -0.23, 0.765), vial_bbox)]:
            prim = UsdGeom.Xform.Define(stage, f'/World/Objects/{instance}').GetPrim()
            asset_path = root / 'objects' / 'chemlab' / asset / 'Aligned.usda'
            prim.GetPayloads().AddPayload(str(asset_path), '/Asset')
            translate(prim, position)
            layout[instance] = {'usd': asset, 'xyz': position, 'xyzw': [0., 0., 0., 1.],
                                'registered': True, 'entity_local_bbox': bbox}
        stage.GetRootLayer().Save()
        instruction = f'Open the {model} {balance["entry"]} door, pick up the medicine vial from the table, place it on the weighing pan, close the door and wait for a stable reading.'
        official = {'instruction': instruction}
        write(directory / 'scene_info.json', {'task_template': TASK, 'scene_id': scene_id, 'layout': layout,
                                              'official_instruction': official, 'balance': balance})
        write(directory / 'instructions.json', {'instructions': [official], 'subtask_steps': []})
        write(directory / 'problems.json', {'problems': []})
        task_info = {**template, 'task_description': {'task_name': instruction, 'english_task_name': instruction, 'init_scene_text': ''}}
        write(directory / 'task_info.json', task_info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=lambda p: Path(p).resolve(), required=True)
    p.add_argument('--assets', type=lambda p: Path(p).absolute(), required=True)
    p.add_argument('--project', type=lambda p: Path(p).resolve(), required=True)
    p.add_argument('--generate-scenes', action='store_true',
                   help='Generate editable scene sources in a project without the checked-in scenes')
    a = p.parse_args()
    destination = a.assets / 'objects' / 'chemlab'
    destination.mkdir(parents=True, exist_ok=True)
    asset_ids = [recipe[1] for recipe in MODELS.values()] + [VIAL]
    existing = [asset_id for asset_id in asset_ids if (destination / asset_id).exists()]
    if existing:
        p.error('Asset directories already exist: ' + ', '.join(existing))
    if a.generate_scenes and (a.project / 'tasks' / TASK_DIRECTORY).exists():
        p.error('A weighing scene package already exists in --project')
    with tempfile.TemporaryDirectory(prefix='.chemlab-import-', dir=destination) as temporary:
        staging = Path(temporary)
        installed = {scene_id: install_model(a.bundle, staging, recipe) for scene_id, recipe in MODELS.items()}
        vial_bbox = install_vial(a.bundle, staging)
        for asset_id in asset_ids:
            (staging / 'objects' / 'chemlab' / asset_id).rename(destination / asset_id)
    if a.generate_scenes:
        scene_files(a.project, a.bundle, a.assets, installed, vial_bbox)
    print(json.dumps(installed, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

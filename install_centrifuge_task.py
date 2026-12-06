"""Create the centrifuge task package (scene 0) from the generated assets.

Writes

    tasks/g2crsb90d_finemanip_centrifuge_cycle/
        task_info.json          robot pose + recording settings (copied from the weighing task)
        data_gen.py
        0/scene.usda            table, centrifuge, rack and three tubes
        0/scene_info.json       layout with asset ids and placement
        0/instructions.json
        0/problems.json
        0/task_info.json

The scene uses the same 1.05 x 1.10 m table as the weighing task (top z = 0.73) so the
robot init pose and camera rig carry over unchanged.
"""

import argparse
import json
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

TASK = 'centrifuge_cycle'
TASK_DIRECTORY = 'g2crsb90d_finemanip_' + TASK
TABLE_TOP = 0.73

CENTRIFUGE = ('chemlab_centrifuge', (-0.08, -0.18, TABLE_TOP))
RACK = ('chemlab_centrifuge_rack', (0.30, -0.18, TABLE_TOP))
TUBES = [('tube_0', (0.24, -0.2025, TABLE_TOP + 0.01)),
         ('tube_1', (0.30, -0.2025, TABLE_TOP + 0.01)),
         ('tube_2', (0.36, -0.2025, TABLE_TOP + 0.01))]
INSTRUCTION = ('Open the HERMLE Z 32 HK centrifuge lid, load the 50 mL tube into a rotor slot, '
               'close the lid and start the run, then open the lid and return the tube to the rack.')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def bounds(stage, prim):
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    return {'min': list(box.GetMin()), 'max': list(box.GetMax())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument('--project', type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument('--scene-id', default='0')
    parser.add_argument('--robot-id', default='g2crsb90d')
    parser.add_argument('--close-lid-at-end', action='store_true')
    args = parser.parse_args()
    assets = args.assets
    project = args.project
    from robot_adapters import load_robot
    adapter = load_robot(args.robot_id, root=project)
    task_directory = adapter.config['scene_task_prefix'] + TASK
    task_root = project / 'tasks' / task_directory
    scene_dir = task_root / args.scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.CreateNew(str(scene_dir / 'scene.usda'))
    world = UsdGeom.Xform.Define(stage, '/World').GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, '/World/Objects')

    table = UsdGeom.Cube.Define(stage, '/World/Table').GetPrim()
    table.GetAttribute('size').Set(1.0)
    UsdGeom.Gprim(table).CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.29, 0.32)])
    UsdPhysics.CollisionAPI.Apply(table)
    x = UsdGeom.Xformable(table)
    x.ClearXformOpOrder()
    t = x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble); t.Set(Gf.Vec3d(0, 0, 0.71))
    s = x.AddScaleOp(UsdGeom.XformOp.PrecisionDouble); s.Set(Gf.Vec3d(1.05, 1.1, 0.04))
    x.SetXformOpOrder([t, s])

    dome = UsdLux.DomeLight.Define(stage, '/World/Light').GetPrim()
    UsdLux.DomeLight(dome).GetPrim().CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float).Set(1200.0)

    layout = {}

    def place(name, asset_id, xyz, yaw=0.0):
        prim = UsdGeom.Xform.Define(stage, f'/World/Objects/{name}').GetPrim()
        prim.GetPayloads().AddPayload(str(assets / 'objects/chemlab' / asset_id / 'Aligned.usda'), '/Asset')
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        tr = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble); tr.Set(Gf.Vec3d(*xyz))
        ops = [tr]
        if yaw:
            r = xf.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble); r.Set(yaw); ops.append(r)
        xf.SetXformOpOrder(ops)
        stage.GetRootLayer().Save()
        stage.Load(prim.GetPath())
        layout[name] = {'usd': asset_id, 'xyz': list(xyz), 'xyzw': [0., 0., 0., 1.],
                        'registered': True, 'entity_local_bbox': bounds(stage, prim)}

    place('centrifuge', CENTRIFUGE[0], CENTRIFUGE[1])
    place('rack', RACK[0], RACK[1])
    for name, xyz in TUBES:
        place(name, 'chemlab_centrifuge_tube', xyz)
    stage.GetRootLayer().Save()

    template = json.loads((project / 'tasks/g2crsb90d_finemanip_weigh_medicine_vial/task_info.json').read_text())
    template['task_name'] = task_directory
    close_at_end = bool(args.close_lid_at_end or args.robot_id == 'g2crsb_o6_v2')
    instruction = (
        'Open the HERMLE Z 32 HK centrifuge lid, load the 50 mL tube into a rotor slot, '
        'close the lid and start the run, then open the lid, return the tube to the rack, '
        'and close the lid.'
        if close_at_end else INSTRUCTION
    )
    template['task_description'] = {'task_name': instruction, 'english_task_name': instruction,
                                    'init_scene_text': ''}
    write(task_root / 'task_info.json', template)
    write(scene_dir / 'task_info.json', template)
    (task_root / 'data_gen.py').write_text('from collection_programs import execute_task\n', encoding='utf-8')

    official = {'instruction': instruction}
    centrifuge_meta = {
        'usd': CENTRIFUGE[0],
        'xyz': list(CENTRIFUGE[1]),
        'lid_hinge_local_m': [0.0, 0.421, 0.297],
        'lid_open_deg': 65.0 if args.robot_id == 'g2crsb_o6_v2' else 105.0,
        'rotor_center_local_m': [0.0, 0.190, 0.260],
        'slot_radius_m': 0.055,
        'slots': 6,
        'tube_usd': 'chemlab_centrifuge_tube',
        'rack_usd': RACK[0],
    }
    if close_at_end:
        centrifuge_meta['close_lid_at_end'] = True
    if args.robot_id == 'g2crsb_o6_v2':
        centrifuge_meta['rotor_slot_local_m'] = [0.0, 0.135, 0.1685]
        centrifuge_meta['rack_slot_local_m'] = [-0.02838, -0.01750, 0.0005]
    write(scene_dir / 'scene_info.json', {
        'task_template': TASK,
        'scene_id': args.scene_id,
        'layout': layout,
        'official_instruction': official,
        'centrifuge': centrifuge_meta,
    })
    write(scene_dir / 'instructions.json', {'instructions': [official], 'subtask_steps': []})
    write(scene_dir / 'problems.json', {'problems': []})
    print(json.dumps({'task': task_directory, 'scene': args.scene_id,
                      'robot_id': args.robot_id, 'close_lid_at_end': close_at_end,
                      'objects': list(layout)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

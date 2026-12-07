"""Build the centrifuge scene assets (device, tube, rack) for the GenieSim asset catalog.

Geometry follows the HERMLE Z 32 HK dimensions recorded in the team MuJoCo scene
(`battery-lab-mujoco/src/battery_lab/assets/instruments/z32hk/scene.xml`):

    cabinet          0.398 x 0.650 x 0.297 m
    cover            y 0.000..0.421, top z 0.297..0.325, smoked observation port
    origin           work surface, centre of the cabinet front edge, +Y to the rear
    panel            ten spring keys and one dial on the front fascia

The MuJoCo model welds the cover shut (`closed_cover`); this asset turns it into a
back-hinged lid so the pipeline can open it, load tubes, close it and run the rotor.
Tube and rack measurements come from `contrainer/opentrons_50ml_tube.xml`
(Corning Falcon 352070, 55 g) and the Opentrons 4-in-1 rack.

All dimensions are metres, +Z up.  Each asset is written as

    objects/chemlab/<asset_id>/Aligned.usda
    objects/chemlab/<asset_id>/item.py
    objects/chemlab/<asset_id>/description.py
    objects/chemlab/<asset_id>/object_parameters.json
"""

import argparse
import json
import math
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

# ---------------------------------------------------------------- centrifuge
W, D, H = 0.398, 0.650, 0.297          # cabinet
FRONT_TOP = 0.240                       # lower front section that holds the rotor
COVER_Y = 0.421                         # cover covers y = 0 .. COVER_Y
COVER_T = 0.028
COVER_Z = H + 0.002                     # 2 mm clearance avoids coplanar faces
ROTOR_R = 0.090
ROTOR_H = 0.040
ROTOR_Y = 0.190
ROTOR_Z = FRONT_TOP + ROTOR_H / 2       # rotor rests on the front section
WELL_RING = 0.055
WELL_R = 0.021
WELL_H = 0.060
WELLS = 6
FASCIA = (0.354, 0.036, 0.184)

# ---------------------------------------------------------------- tube
TUBE_TIP_R, TUBE_TIP_H = 0.006, 0.015
TUBE_BARREL_R, TUBE_BARREL_H = 0.01397, 0.085
TUBE_NECK_R, TUBE_NECK_H = 0.01575, 0.005
TUBE_CAP_R, TUBE_CAP_H = 0.0165, 0.012
TUBE_MASS = 0.055

# ---------------------------------------------------------------- rack
RACK = (0.200, 0.120, 0.075)
RACK_HOLE_R = 0.018
RACK_COLS, RACK_ROWS = 3, 2

COLOURS = {
    'housing': (0.90, 0.90, 0.91),
    'panel': (0.10, 0.11, 0.12),
    'display': (0.05, 0.32, 0.34),
    'key': (0.62, 0.64, 0.66),
    'dial': (0.20, 0.21, 0.23),
    'lid': (0.86, 0.87, 0.88),
    'glass': (0.05, 0.06, 0.07),
    'rotor': (0.32, 0.33, 0.36),
    'well': (0.16, 0.16, 0.18),
    'tube': (0.86, 0.93, 0.92),
    'cap': (0.06, 0.24, 0.52),
    'rack': (0.22, 0.23, 0.24),
}


def stage_at(path, root):
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def xform(stage, path, translate=(0, 0, 0), scale=None, rot_x=None, rot_z=None):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    t = x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    t.Set(Gf.Vec3d(*translate))
    order = [t]
    if rot_x is not None:
        r = x.AddRotateXOp(UsdGeom.XformOp.PrecisionDouble)
        r.Set(rot_x)
        order.append(r)
    if rot_z is not None:
        r = x.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
        r.Set(rot_z)
        order.append(r)
    if scale is not None:
        s = x.AddScaleOp(UsdGeom.XformOp.PrecisionDouble)
        s.Set(Gf.Vec3d(*scale))
        order.append(s)
    x.SetXformOpOrder(order)
    return prim


def cube(stage, path, size, translate, colour, *, collide=True, rigid=None):
    prim = UsdGeom.Cube.Define(stage, path).GetPrim()
    prim.GetAttribute('size').Set(1.0)
    UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*COLOURS[colour])])
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    t = x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    t.Set(Gf.Vec3d(*translate))
    s = x.AddScaleOp(UsdGeom.XformOp.PrecisionDouble)
    s.Set(Gf.Vec3d(*size))
    x.SetXformOpOrder([t, s])
    if collide:
        UsdPhysics.CollisionAPI.Apply(prim)
    if rigid is not None:
        UsdPhysics.RigidBodyAPI.Apply(prim)
    return prim


def cylinder(stage, path, radius, height, translate, colour, *, collide=True, rot_x=None):
    prim = UsdGeom.Cylinder.Define(stage, path).GetPrim()
    prim.GetAttribute('radius').Set(radius)
    prim.GetAttribute('height').Set(height)
    UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*COLOURS[colour])])
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    t = x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    t.Set(Gf.Vec3d(*translate))
    order = [t]
    if rot_x is not None:
        r = x.AddRotateXOp(UsdGeom.XformOp.PrecisionDouble)
        r.Set(rot_x)
        order.append(r)
    x.SetXformOpOrder(order)
    if collide:
        UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def revolute(stage, path, body0, body1, pos0, pos1, axis, lower, upper, *, drive=False):
    joint = UsdPhysics.RevoluteJoint.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*pos0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*pos1))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateAxisAttr().Set(axis)
    joint.CreateLowerLimitAttr().Set(lower)
    joint.CreateUpperLimitAttr().Set(upper)
    if drive:
        d = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular')
        d.CreateTypeAttr().Set('force')
        d.CreateStiffnessAttr().Set(0.0)
        d.CreateDampingAttr().Set(0.0)
        d.CreateMaxForceAttr().Set(0.5)
    return joint


def register(root, asset_id, model, stage, bounds, *, mass=None, articulation=False):
    url = f'objects/chemlab/{asset_id}/Aligned.usda'
    directory = root / 'objects' / 'chemlab' / asset_id
    size = [hi - lo for lo, hi in zip(bounds['min'], bounds['max'])]
    centre = [(hi + lo) / 2 for lo, hi in zip(bounds['min'], bounds['max'])]
    item = {
        'id': asset_id,
        'size': size,
        'url': url,
        'shapes': [{'name': 'bbox', 'position': centre, 'quaternion': [1.0, 0.0, 0.0, 0.0],
                    'scale': [1.0, 1.0, 1.0], 'size': size, 'type': 'cube'}],
        'up_axis': 'z',
        'has_articulation': articulation,
    }
    if mass is not None:
        item['weight'] = mass
    (directory / 'item.py').write_text(repr(item) + '\n', encoding='utf-8')
    description = {
        'name': model,
        'semantic_name': [model],
        'unit': 'm',
        'dimensions': size,
        'description': f'{model} with its physical manipulation geometry. Source: HERMLE Z 32 HK dimensions from the team MuJoCo bench scene, rebuilt for Isaac.',
    }
    (directory / 'description.py').write_text(repr(description) + '\n', encoding='utf-8')
    (directory / 'object_parameters.json').write_text(
        json.dumps({'id': asset_id, 'units': 'm', 'bounds': bounds}, ensure_ascii=False, indent=2),
        encoding='utf-8')
    stage.GetRootLayer().Save()


def bounds_of(stage, prim):
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    return {'min': list(box.GetMin()), 'max': list(box.GetMax())}


# ---------------------------------------------------------------- the device
def build_centrifuge(root, directory):
    stage = stage_at(directory / 'Aligned.usda', '/Asset')
    entity = xform(stage, '/Asset/entity')
    UsdPhysics.RigidBodyAPI.Apply(entity)
    UsdPhysics.MassAPI.Apply(entity).CreateMassAttr().Set(28.0)

    # rear housing keeps full height; the front section is lower so the rotor shows
    cube(stage, '/Asset/entity/rear_housing', (W, D - COVER_Y, H - 0.008),
         (0, (D + COVER_Y) / 2, 0.008 + (H - 0.008) / 2), 'housing')
    cube(stage, '/Asset/entity/front_body', (W, COVER_Y, FRONT_TOP - 0.008),
         (0, COVER_Y / 2, 0.008 + (FRONT_TOP - 0.008) / 2), 'housing')
    for sx, tx in ((-1, 'l'), (1, 'r')):
        for sy, ty in ((0.030, 'f'), (0.615, 'b')):
            cylinder(stage, f'/Asset/entity/foot_{tx}{ty}', 0.018, 0.008,
                     (sx * 0.162, sy, 0.004), 'dial')

    # front fascia with display, ten keys and the dial
    cube(stage, '/Asset/entity/fascia', FASCIA, (0, -FASCIA[1] / 2 + 0.0005, 0.103), 'housing', collide=False)
    cube(stage, '/Asset/entity/display', (0.110, 0.004, 0.050), (0, -0.0362, 0.150), 'display', collide=False)
    for row in range(2):
        for col in range(5):
            cube(stage, f'/Asset/entity/key_{row}{col}', (0.012, 0.004, 0.010),
                 (0.075 - col * 0.016, -0.0365, 0.104 - row * 0.016), 'key', collide=False)
    cylinder(stage, '/Asset/entity/dial', 0.021, 0.012, (0.115, -0.0375, 0.104), 'dial',
             collide=False, rot_x=90.0)

    # rotor with six wells
    rotor = xform(stage, '/Asset/entity/rotor', translate=(0, ROTOR_Y, ROTOR_Z))
    UsdPhysics.RigidBodyAPI.Apply(rotor)
    UsdPhysics.MassAPI.Apply(rotor).CreateMassAttr().Set(1.5)
    cylinder(stage, '/Asset/entity/rotor/disc', ROTOR_R, ROTOR_H, (0, 0, 0), 'rotor')
    for index in range(WELLS):
        angle = 2 * math.pi * index / WELLS
        cylinder(stage, f'/Asset/entity/rotor/well_{index}', WELL_R, WELL_H,
                 (WELL_RING * math.cos(angle), WELL_RING * math.sin(angle), 0.015), 'well', collide=False)

    # back-hinged lid with the smoked observation port
    lid = xform(stage, '/Asset/entity/lid', translate=(0, COVER_Y, COVER_Z))
    UsdPhysics.RigidBodyAPI.Apply(lid)
    UsdPhysics.MassAPI.Apply(lid).CreateMassAttr().Set(2.0)
    cube(stage, '/Asset/entity/lid/shell', (W, COVER_Y, COVER_T),
         (0, -COVER_Y / 2, COVER_T / 2), 'lid')
    cube(stage, '/Asset/entity/lid/port', (0.170, 0.170, 0.004),
         (0, -COVER_Y / 2, COVER_T + 0.001), 'glass', collide=False)

    revolute(stage, '/Asset/entity/lid_joint', '/Asset/entity', '/Asset/entity/lid',
             (0, COVER_Y, COVER_Z), (0, 0, 0), 'X', -105.0, 0.0)
    revolute(stage, '/Asset/entity/rotor_joint', '/Asset/entity', '/Asset/entity/rotor',
             (0, ROTOR_Y, ROTOR_Z), (0, 0, 0), 'Z', -3600.0, 3600.0, drive=True)

    bounds = bounds_of(stage, entity)
    register(root, 'chemlab_centrifuge', 'HERMLE Z 32 HK centrifuge (hinged lid, 6 x 50 mL rotor)',
             stage, bounds, mass=28.0, articulation=False)
    return bounds


def build_tube(root, directory):
    stage = stage_at(directory / 'Aligned.usda', '/Asset')
    entity = xform(stage, '/Asset/entity')
    UsdPhysics.RigidBodyAPI.Apply(entity)
    UsdPhysics.MassAPI.Apply(entity).CreateMassAttr().Set(TUBE_MASS)
    cylinder(stage, '/Asset/entity/tip', TUBE_TIP_R, TUBE_TIP_H, (0, 0, TUBE_TIP_H / 2), 'tube')
    cylinder(stage, '/Asset/entity/barrel', TUBE_BARREL_R, TUBE_BARREL_H,
             (0, 0, TUBE_TIP_H + TUBE_BARREL_H / 2), 'tube')
    neck_z = TUBE_TIP_H + TUBE_BARREL_H
    cylinder(stage, '/Asset/entity/neck', TUBE_NECK_R, TUBE_NECK_H, (0, 0, neck_z + TUBE_NECK_H / 2), 'tube')
    cap_z = neck_z + TUBE_NECK_H
    cylinder(stage, '/Asset/entity/cap', TUBE_CAP_R, TUBE_CAP_H, (0, 0, cap_z + TUBE_CAP_H / 2), 'cap')
    bounds = bounds_of(stage, entity)
    register(root, 'chemlab_centrifuge_tube', 'Corning Falcon 352070 50 mL conical tube',
             stage, bounds, mass=TUBE_MASS)
    return bounds


def build_rack(root, directory):
    stage = stage_at(directory / 'Aligned.usda', '/Asset')
    entity = xform(stage, '/Asset/entity')
    UsdPhysics.RigidBodyAPI.Apply(entity)
    UsdPhysics.MassAPI.Apply(entity).CreateMassAttr().Set(0.35)
    cube(stage, '/Asset/entity/base', (RACK[0], RACK[1], 0.010), (0, 0, 0.005), 'rack')
    for sx, tx in ((-1, 'l'), (1, 'r')):
        for sy, ty in ((-1, 'f'), (1, 'b')):
            cube(stage, f'/Asset/entity/post_{tx}{ty}', (0.012, 0.012, RACK[2] - 0.020),
                 (sx * (RACK[0] / 2 - 0.010), sy * (RACK[1] / 2 - 0.010), (RACK[2] - 0.010) / 2), 'rack')
    cube(stage, '/Asset/entity/top_plate', (RACK[0], RACK[1], 0.008), (0, 0, RACK[2] - 0.004), 'rack')
    for row in range(RACK_ROWS):
        for col in range(RACK_COLS):
            y = (row - (RACK_ROWS - 1) / 2) * 0.045
            x = (col - (RACK_COLS - 1) / 2) * 0.060
            cylinder(stage, f'/Asset/entity/guide_{row}{col}', RACK_HOLE_R, 0.030,
                     (x, y, RACK[2] - 0.020), 'rack', collide=False)
    bounds = bounds_of(stage, entity)
    register(root, 'chemlab_centrifuge_rack', 'Opentrons 4-in-1 50 mL tube rack',
             stage, bounds, mass=0.35)
    return bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=lambda p: Path(p).resolve(), required=True,
                        help='GenieSimAssets root (the directory that contains objects/)')
    parser.add_argument('--force', action='store_true', help='replace existing asset directories')
    args = parser.parse_args()
    root = args.assets
    plan = {
        'chemlab_centrifuge': build_centrifuge,
        'chemlab_centrifuge_tube': build_tube,
        'chemlab_centrifuge_rack': build_rack,
    }
    result = {}
    for asset_id, builder in plan.items():
        directory = root / 'objects' / 'chemlab' / asset_id
        if directory.exists():
            if not args.force:
                raise SystemExit(f'Asset directory already exists: {directory}')
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        result[asset_id] = builder(root, directory)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

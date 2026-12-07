"""Build a preview scene for the centrifuge assets (table + device + rack + tubes + camera)."""

import argparse
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics


def look_at(eye, target, up=(0, 0, 1)):
    ex, ey, ez = eye
    tx, ty, tz = target
    fx, fy, fz = tx - ex, ty - ey, tz - ez
    n = math.sqrt(fx * fx + fy * fy + fz * fz)
    fx, fy, fz = fx / n, fy / n, fz / n
    ux, uy, uz = up
    rx, ry, rz = fy * uz - fz * uy, fz * ux - fx * uz, fx * uy - fy * ux
    n = math.sqrt(rx * rx + ry * ry + rz * rz)
    rx, ry, rz = rx / n, ry / n, rz / n
    ux, uy, uz = ry * fz - rz * fy, rz * fx - rx * fz, rx * fy - ry * fx
    m00, m01, m02 = rx, ux, -fx
    m10, m11, m12 = ry, uy, -fy
    m20, m21, m22 = rz, uz, -fz
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return Gf.Quatd(w, Gf.Vec3d(x, y, z))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--lid-open', type=float, default=0.0)
    p.add_argument('--eye', default='0.10,-1.25,1.55')
    p.add_argument('--target', default='0.10,-0.05,0.80')
    a = p.parse_args()
    assets = Path(a.assets).resolve()
    out = Path(a.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.CreateNew(str(out))
    world = UsdGeom.Xform.Define(stage, '/World').GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, '/World/Objects')

    def place(name, asset_id, xyz, yaw=0.0):
        prim = UsdGeom.Xform.Define(stage, f'/World/Objects/{name}').GetPrim()
        prim.GetPayloads().AddPayload(str(assets / 'objects/chemlab' / asset_id / 'Aligned.usda'), '/Asset')
        x = UsdGeom.Xformable(prim)
        x.ClearXformOpOrder()
        t = x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        t.Set(Gf.Vec3d(*xyz))
        ops = [t]
        if yaw:
            r = x.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
            r.Set(yaw)
            ops.append(r)
        x.SetXformOpOrder(ops)

    table = UsdGeom.Cube.Define(stage, '/World/Table').GetPrim()
    table.GetAttribute('size').Set(1.0)
    UsdGeom.Gprim(table).CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.29, 0.32)])
    UsdPhysics.CollisionAPI.Apply(table)
    tx = UsdGeom.Xformable(table)
    tx.ClearXformOpOrder()
    tt = tx.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble); tt.Set(Gf.Vec3d(0, 0, 0.71))
    ts = tx.AddScaleOp(UsdGeom.XformOp.PrecisionDouble); ts.Set(Gf.Vec3d(1.05, 1.1, 0.04))
    tx.SetXformOpOrder([tt, ts])

    place('centrifuge', 'chemlab_centrifuge', (0.0, -0.28, 0.73))
    if a.lid_open:
        lid = UsdGeom.Xform.Define(stage, '/World/Objects/centrifuge/entity/lid').GetPrim()
        lx = UsdGeom.Xformable(lid)
        rx = lx.AddRotateXOp(UsdGeom.XformOp.PrecisionDouble)
        rx.Set(-abs(a.lid_open))
        lx.SetXformOpOrder([rx])
    place('rack', 'chemlab_centrifuge_rack', (0.40, -0.16, 0.73))
    for i, (dx, dy) in enumerate([(-0.06, -0.0225), (0.0, -0.0225), (0.06, -0.0225)]):
        place(f'tube_{i}', 'chemlab_centrifuge_tube', (0.40 + dx, -0.16 + dy, 0.735), yaw=0.3 * i)

    camera = UsdGeom.Camera.Define(stage, '/World/Camera').GetPrim()
    eye = tuple(float(v) for v in a.eye.split(','))
    target = tuple(float(v) for v in a.target.split(','))
    x = UsdGeom.Xformable(camera)
    x.ClearXformOpOrder()
    t = x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble); t.Set(Gf.Vec3d(*eye))
    o = x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble); o.Set(look_at(eye, target))
    x.SetXformOpOrder([t, o])
    UsdGeom.Camera(camera).GetFocalLengthAttr().Set(18.5)
    UsdGeom.Camera(camera).GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))

    dome = UsdLux.DomeLight.Define(stage, '/World/DomeLight').GetPrim()
    dome.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float).Set(1200.0)
    key = UsdLux.DistantLight.Define(stage, '/World/KeyLight').GetPrim()
    key.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float).Set(600.0)
    UsdLux.DistantLight(key).GetAngleAttr().Set(2.0)
    kx = UsdGeom.Xformable(key)
    kx.ClearXformOpOrder()
    ko = kx.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    ko.Set(look_at((0.5, -0.8, 2.2), (0, 0, 0.8)))
    kx.SetXformOpOrder([ko])

    stage.GetRootLayer().Save()
    print(out)


if __name__ == '__main__':
    main()

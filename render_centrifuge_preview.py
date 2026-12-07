"""Render one still of a USD scene with Isaac Sim + Replicator (headless)."""

import argparse
import shutil
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--scene', required=True)
parser.add_argument('--out', required=True)
parser.add_argument('--camera', default='/World/Camera')
parser.add_argument('--width', type=int, default=1280)
parser.add_argument('--height', type=int, default=800)
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402

omni.usd.get_context().open_stage(args.scene)
for _ in range(30):
    app.update()

render_product = rep.create.render_product(args.camera, (args.width, args.height))
workdir = Path(tempfile.mkdtemp(prefix='render-', dir='/tmp'))
writer = rep.WriterRegistry.get('BasicWriter')
writer.initialize(output_dir=str(workdir), rgb=True)
writer.attach([render_product])
for _ in range(3):
    rep.orchestrator.step()
writer.detach()

images = sorted(workdir.glob('rgb_*.png'))
if not images:
    raise SystemExit('no image written: ' + str(list(workdir.iterdir())))
shutil.copyfile(images[0], args.out)
print('saved', args.out)
app.close()

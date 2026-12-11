"""Render a recorded three-condition trial and its presentation stills."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pybullet as pb

from .robot import DT
from .world import write_replay_urdf


CONDITIONS = (
    ("open_reach", "Reaching in open space", "The motor aims directly at the green target."),
    ("blocked_reach", "The direct path is blocked", "The same motor aims through the red sphere."),
    ("learned_detour", "The learned detour", "A learned waypoint guides the flange over the sphere."),
)
NAVY = "#30394C"


def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


class Camera:
    def __init__(self, urdf, scene):
        self.cid = pb.connect(pb.DIRECT)
        self.arm = pb.loadURDF(str(urdf), useFixedBase=True, physicsClientId=self.cid)
        floor = pb.createVisualShape(pb.GEOM_BOX, halfExtents=[2, 2, .005],
                                     rgbaColor=[.87, .89, .92, 1], physicsClientId=self.cid)
        pb.createMultiBody(0, -1, floor, [0, 0, -.012], physicsClientId=self.cid)
        self.goal = self.ball(.019, [.06, .82, .33, 1], scene["case"]["target"])
        self.sphere = self.ball(scene["radius"], [.9, .13, .095, 1], scene["center"])
        self.tip = self.ball(.012, [.99, .54, .04, 1], [0, 0, -3])
        self.trail = [self.ball(.004, [.96, .51, .08, 1], [0, 0, -3]) for _ in range(51)]
        self.center = scene["center"]
        self.view = pb.computeViewMatrixFromYawPitchRoll([.2, 0, .49], 1.48, 98, -12, 0, 2)
        self.projection = pb.computeProjectionMatrixFOV(40, 4/3, .04, 5)

    def ball(self, radius, color, position):
        visual = pb.createVisualShape(pb.GEOM_SPHERE, radius=radius, rgbaColor=color,
                                      physicsClientId=self.cid)
        return pb.createMultiBody(0, -1, visual, position, physicsClientId=self.cid)

    def move(self, body, pos):
        pb.resetBasePositionAndOrientation(body, pos, [0, 0, 0, 1], physicsClientId=self.cid)

    def render(self, joints, xyz, k, obstacle):
        for i, angle in enumerate(joints[k]):
            pb.resetJointState(self.arm, i, angle, physicsClientId=self.cid)
        self.move(self.sphere, self.center if obstacle else [0, 0, -3])
        self.move(self.tip, xyz[k])
        for j, dot in enumerate(self.trail):
            self.move(dot, xyz[2*j] if 2*j < k else [0, 0, -3])
        rgba = pb.getCameraImage(720, 540, self.view, self.projection,
                                 shadow=1, lightDirection=[1, -.7, 2],
                                 renderer=pb.ER_TINY_RENDERER, physicsClientId=self.cid)[2]
        return Image.fromarray(np.asarray(rgba, dtype=np.uint8).reshape(540, 720, 4)).convert("RGB")


def frame(camera, heading, description, case, step, error, status):
    img = Image.new("RGB", (1200, 676), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 1199, 90), fill=NAVY)
    draw.text((36, 21), heading, font=font(37, True), fill="white")
    img.paste(camera, (472, 98))
    draw.multiline_text((32, 119), description, font=font(26), fill=NAVY, spacing=9)
    draw.text((32, 265), f"Simulated time     {step*DT:.2f} s", font=font(24), fill=NAVY)
    draw.text((32, 318), f"Target distance    {error*100:.1f} cm", font=font(24), fill=NAVY)
    draw.text((32, 384), status, font=font(29, True), fill=NAVY)
    draw.text((32, 543), "Orange   flange and path", font=font(20), fill="#9B5400")
    draw.text((32, 575), "Green     target", font=font(20), fill="#1D7145")
    draw.text((32, 607), "Red         solid obstacle", font=font(20), fill="#A53128")
    draw.text((1180, 649), f"Recorded PyBullet trial {case}  |  half-speed replay",
              font=font(17), fill=NAVY, anchor="ra")
    return img


def main():
    import textwrap
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results_obstacles"))
    parser.add_argument("--case", default="test-001")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scenes = json.loads((args.results / "scenes.json").read_text())
    scene = next((s for s in scenes if s["case"]["name"] == args.case), None)
    if scene is None:
        parser.error("Unknown case. See scenes.json.")
    with (args.results / "trials.csv").open(newline="") as fp:
        rows = {r["policy"]:r for r in csv.DictReader(fp) if r["case"] == args.case}
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        import imageio_ffmpeg
        encoder = imageio_ffmpeg.get_ffmpeg_exe()
    args.out.mkdir(parents=True, exist_ok=False)
    video = args.out / "Panda_reaching_and_obstacle_avoidance.mp4"
    with TemporaryDirectory() as tmp, np.load(args.results / "traces.npz") as traces:
        urdf = Path(tmp) / "robot.urdf"
        write_replay_urdf(urdf)
        cam = Camera(urdf, scene)
        cmd = [encoder, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1200x676",
               "-r", "10", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(video)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for key, heading, desc in CONDITIONS:
                root = f"{args.case}__{key}"
                q, xyz = traces[root + "__q"], traces[root + "__xyz"]
                for k in range(len(q)):
                    image = cam.render(q, xyz, k, key != "open_reach")
                    if k == 0 and key == "learned_detour":
                        image.save(args.out / "start.png")
                    if k == int(np.argmax(xyz[:, 2])) and key == "learned_detour":
                        image.save(args.out / "apex.png")
                    if k == len(q)-1:
                        image.save(args.out / (key + ".png"))
                    error = np.linalg.norm(xyz[k] - scene["case"]["target"])
                    status = "Moving" if k < len(q)-1 else rows[key]["outcome"].capitalize()
                    rgb = frame(image, heading, textwrap.fill(desc, 28), args.case, k, error, status)
                    copies = 10 if k == 0 else 23 if k == len(q)-1 else 1
                    for _ in range(copies):
                        proc.stdin.write(rgb.tobytes())
        finally:
            pb.disconnect(cam.cid)
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("Video encoder failed")
    print(video)


if __name__ == "__main__":
    main()


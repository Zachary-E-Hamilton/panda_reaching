"""Replay measured joint traces as a three-controller, two-case MP4."""

import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pybullet as p

from .dataset import read_cases
from .experiment import read_json, read_npz
from .robot import DT, POLICY_HZ, RADIUS
from .world import write_replay_urdf


W, H = 1280, 720
COLORS = ("#405065", "#a65818", "#007b83")
INK = "#122331"
SUBTLE = "#465668"
CARD_X = (24, 440, 856)
CARD_W = 400


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


TITLE = font(36, True)
LABEL = font(20, True)
BODY = font(17)
SMALL = font(14)


class View:
    def __init__(self, path):
        self.cid = p.connect(p.DIRECT)
        self.arm = p.loadURDF(str(path), useFixedBase=True, physicsClientId=self.cid)
        floor = p.createVisualShape(p.GEOM_BOX, halfExtents=[3, 3, 0.005],
                                    rgbaColor=[0.88, 0.91, 0.94, 1], physicsClientId=self.cid)
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=floor, basePosition=[0, 0, -0.01],
                          physicsClientId=self.cid)
        self.goal = self.marker(0.021, [0.05, 0.76, 0.26, 1])
        self.tip = self.marker(0.012, [0.95, 0.50, 0.06, 1])
        self.view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.27, 0.04, 0.43], distance=1.20,
            yaw=137, pitch=-22, roll=0, upAxisIndex=2)
        self.proj = p.computeProjectionMatrixFOV(43, 388 / 300, 0.05, 5)

    def marker(self, radius, rgba):
        vs = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=rgba, physicsClientId=self.cid)
        return p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs, physicsClientId=self.cid)

    def render(self, q, xyz, target):
        for i, angle in enumerate(q):
            p.resetJointState(self.arm, i, float(angle), physicsClientId=self.cid)
        p.resetBasePositionAndOrientation(self.goal, target, [0, 0, 0, 1], physicsClientId=self.cid)
        p.resetBasePositionAndOrientation(self.tip, xyz, [0, 0, 0, 1], physicsClientId=self.cid)
        _, _, rgba, _, _ = p.getCameraImage(
            388, 300, viewMatrix=self.view, projectionMatrix=self.proj,
            shadow=1, lightDirection=[1, -1, 2], renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.cid)
        return Image.fromarray(np.asarray(rgba, dtype=np.uint8).reshape(300, 388, 4)).convert("RGB")


def error_chart(draw, left, top, errors, k, color, ceiling):
    width, height = 356, 94
    right, bot = left + width, top + height
    draw.line((left, top, left, bot, right, bot), fill="#aeb9c5", width=1)
    def point(i, y):
        return (left + i * DT / 5 * width, bot - y / ceiling * height)
    y2 = point(0, RADIUS * 100)[1]
    draw.line((left, y2, right, y2), fill="#7db997", width=1)
    draw.text((right - 37, max(top, y2 - 17)), "2 cm", font=SMALL, fill="#267043")
    values = [point(i, e) for i, e in enumerate(errors[:k + 1])]
    if len(values) > 1:
        draw.line(values, fill=color, width=3)
    x, y = values[-1]
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    draw.text((left, bot + 5), "0 s", font=SMALL, fill=SUBTLE)
    draw.text((right - 22, bot + 5), "5 s", font=SMALL, fill=SUBTLE)


def make_frame(view, target, label, case_name, items, step, engine):
    img = Image.new("RGB", (W, H), "#eff3f6")
    draw = ImageDraw.Draw(img)
    draw.text((24, 22), "Learning a Panda arm to reach", fill=INK, font=TITLE)
    draw.text((26, 72), f"{label}  |  {case_name}  |  Same start and target for all controllers",
              fill=SUBTLE, font=BODY)
    draw.text((1253, 76), f"{step * DT:.2f} s", anchor="ra", fill=INK, font=LABEL)
    ceiling = max(12, 1.05 * max(np.max(item["error"]) for item in items))
    for left, color, item in zip(CARD_X, COLORS, items):
        k = min(step, len(item["q"]) - 1)
        done = step >= len(item["q"]) - 1
        draw.rounded_rectangle((left, 113, left + CARD_W, 641), radius=12, fill="white")
        draw.text((left + 14, 125), item["name"], fill=color, font=LABEL)
        camera = item.get("camera")
        if camera is None or item.get("rendered_index") != k:
            camera = view.render(item["q"][k], item["xyz"][k], target)
            item["camera"], item["rendered_index"] = camera, k
        img.paste(camera, (left + 6, 161))
        draw.text((left + 14, 477), f"Distance: {item['error'][k]:.1f} cm",
                  fill=INK, font=LABEL)
        status = item["outcome"].replace("_", " ") if done else "running"
        draw.text((left + CARD_W - 14, 482), status, anchor="ra", font=BODY,
                  fill="#216842" if status == "success" else SUBTLE)
        error_chart(draw, left + 19, 512, item["error"], k, color, ceiling)
    draw.ellipse((26, 666, 40, 680), fill="#39a964")
    draw.text((48, 662), "target", font=BODY, fill=SUBTLE)
    draw.ellipse((126, 666, 140, 680), fill="#e99233")
    draw.text((148, 662), "flange", font=BODY, fill=SUBTLE)
    draw.text((1253, 675), f"Recorded {engine} trajectories, replayed at 20 Hz",
              anchor="ra", font=BODY, fill=SUBTLE)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_refined"))
    parser.add_argument("--video", type=Path, default=Path("panda_reaching_demo.mp4"))
    parser.add_argument("--preview", type=Path, help="Write one image instead of encoding video")
    args = parser.parse_args()
    cfg = read_json(args.out / "settings.json")
    mlp = f"mlp_{cfg['configuration']['sizes'][-1]}_{cfg['configuration']['seeds'][0]}"
    engine = "PyBullet" if cfg["backend"] == "bullet" else "Gazebo"
    cases = read_cases(args.out)
    traces = read_npz(args.out / "traces.npz")
    with (args.out / "trials.csv").open(newline="", encoding="utf-8") as f:
        rows = {(r["case"], r["model"]): r["outcome"] for r in csv.DictReader(f)}
    if not args.preview and args.video.exists():
        parser.error("Output video exists; choose a new --video.")
    with TemporaryDirectory(prefix="panda_demo_") as tmp:
        urdf = Path(tmp) / "panda.urdf"
        write_replay_urdf(urdf)
        view = View(urdf)
        encoder = None if args.preview else subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{W}x{H}", "-framerate", str(POLICY_HZ),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.video),
        ], stdin=subprocess.PIPE)
        try:
            for suite, label in (("main", "New target in training workspace"),
                                 ("ood", "Target in held-out region")):
                case = cases[suite][0]
                linear = "linear_mask" if (case.name, "linear_mask") in rows else "linear"
                controllers = [("expert", "Jacobian expert"),
                               (linear, "Linear, masked" if linear.endswith("mask") else "Linear"),
                               (mlp, "Neural, masked" if "variant" in cfg else "Neural, unmasked")]
                items = []
                for key, name in controllers:
                    root = f"{case.name}__{key}"
                    q, xyz = traces[root + "__q"], traces[root + "__xyz"]
                    items.append({"name": name, "q": q, "xyz": xyz, "outcome": rows[case.name, key],
                                  "error": np.linalg.norm(xyz - case.target, axis=1) * 100})
                if args.preview:
                    make_frame(view, case.target, label, case.name, items, 18, engine).save(args.preview)
                    return
                last = max(len(item["q"]) for item in items) - 1
                for k in range(last + 21):
                    frame = make_frame(view, case.target, label, case.name, items, min(k, last), engine)
                    encoder.stdin.write(frame.tobytes())
                print(f"Replayed {case.name}, {last * DT:.2f} s of simulation", flush=True)
        finally:
            p.disconnect(view.cid)
            if encoder:
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("ffmpeg could not encode the replay.")
    print(f"Wrote {args.video}")


if __name__ == "__main__":
    main()

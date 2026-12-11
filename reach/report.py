"""Build the final PDF from the recorded experiment outputs."""

import argparse
import json
import os
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

W, H = letter
M = 52
BODY = W - 2 * M
INK = colors.HexColor("#1a2633")
MUTED = colors.HexColor("#4a5b6c")
ACCENT = colors.HexColor("#00696d")
LIGHT = colors.HexColor("#eaf3f3")
RULE = colors.HexColor("#cdd8df")
REGULAR, BOLD, ITALIC, BOLD_ITALIC = ("PandaSans", "PandaSans-Bold", "PandaSans-Italic",
                                     "PandaSans-BoldItalic")


def fonts():
    folders = [Path(v) for v in (os.getenv("PANDA_REPORT_FONT_DIR"),
               "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/liberation2") if v]
    for folder in folders:
        sources = [folder / f"LiberationSans-{s}.ttf" for s in
                   ("Regular", "Bold", "Italic", "BoldItalic")]
        if all(f.is_file() for f in sources):
            for name, source in zip((REGULAR, BOLD, ITALIC, BOLD_ITALIC), sources):
                pdfmetrics.registerFont(TTFont(name, str(source)))
            pdfmetrics.registerFontFamily(REGULAR, normal=REGULAR, bold=BOLD,
                                          italic=ITALIC, boldItalic=BOLD_ITALIC)
            return
    raise RuntimeError("Install Liberation Sans fonts or set PANDA_REPORT_FONT_DIR.")


class Report:
    def __init__(self, path):
        fonts()
        self.canvas = Canvas(str(path), pagesize=letter, pageCompression=1, initialFontName=REGULAR)
        self.canvas.setTitle("Learning Robot Arm Reaching from Demonstrations")
        self.canvas.setAuthor("Zachary Hamilton")
        self.canvas.setCreator("MSML642 reaching project")
        self.num = 0

    def page(self, label):
        self.num += 1
        c = self.canvas
        c.setFillColor(ACCENT)
        c.setFont(BOLD, 10)
        c.drawString(M, 747, "MSML642  /  FINAL PROJECT")
        c.setFillColor(MUTED)
        c.setFont(REGULAR, 10)
        c.drawRightString(W - M, 747, label)
        c.setStrokeColor(RULE)
        c.line(M, 735, W - M, 735)
        c.line(M, 52, W - M, 52)
        c.drawString(M, 35, "Zachary Hamilton")
        c.drawRightString(W - M, 35, str(self.num))
        self.y = 710

    def par(self, text, size=10.8, lead=15, after=9, font=REGULAR, color=INK):
        style = ParagraphStyle("p", fontName=font, fontSize=size, leading=lead, textColor=color,
                               alignment=TA_LEFT, allowWidows=0, allowOrphans=0)
        p = Paragraph(text, style)
        _, height = p.wrap(BODY, H)
        if self.y - height < 64:
            raise RuntimeError(f"Page {self.num} overflows: {text[:80]}")
        p.drawOn(self.canvas, M, self.y - height)
        self.y -= height + after

    def heading(self, text):
        self.par(text, 13, 16, 5, BOLD, ACCENT)

    def title(self, text):
        self.par(text, 28, 31, 12, BOLD)

    def figure(self, path, caption, max_h=400):
        with Image.open(path) as im:
            ratio = im.width / im.height
        height = min(BODY / ratio, max_h)
        width = height * ratio
        self.canvas.drawImage(str(path), M + (BODY - width) / 2, self.y - height, width, height)
        self.y -= height + 4
        self.par(caption, 9.1, 12, 11, color=MUTED)

    def table(self, data, widths, highlight=False):
        t = Table(data, colWidths=widths, hAlign="LEFT")
        commands = [
            ("FONTNAME", (0, 0), (-1, 0), BOLD),
            ("FONTNAME", (0, 1), (-1, -1), REGULAR),
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
            ("TEXTCOLOR", (0, 0), (-1, -1), INK),
            ("FONTSIZE", (0, 0), (-1, -1), 9.1),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, RULE),
            ("LINEBELOW", (0, 1), (-1, -1), 0.35, RULE),
        ]
        if highlight:
            commands += [("FONTNAME", (0, -1), (-1, -1), BOLD),
                         ("TEXTCOLOR", (0, -1), (-1, -1), ACCENT)]
        t.setStyle(TableStyle(commands))
        _, height = t.wrap(BODY, H)
        if self.y - height < 64:
            raise RuntimeError(f"Table overflows page {self.num}")
        t.drawOn(self.canvas, M, self.y - height)
        self.y -= height + 11

    def loop(self):
        c = self.canvas
        top = self.y - 1
        gap = 24
        box = (BODY - 2 * gap) / 3
        lefts = [M + i * (box + gap) for i in range(3)]
        for left, (head, label) in zip(lefts, [
                ("Observe", "Joint state + target error"),
                ("Decide", "Expert, linear, or neural"),
                ("Act", "7 joint velocity commands")]):
            c.setFillColor(LIGHT)
            c.setStrokeColor(RULE)
            c.roundRect(left, top - 43, box, 43, 5, fill=1, stroke=1)
            c.setFillColor(ACCENT)
            c.setFont(BOLD, 10)
            c.drawCentredString(left + box / 2, top - 16, head)
            c.setFillColor(INK)
            c.setFont(REGULAR, 9)
            c.drawCentredString(left + box / 2, top - 32, label)
        c.setStrokeColor(ACCENT)
        for left in lefts[:2]:
            x, y = left + box + 5, top - 22
            c.line(x, y, x + 15, y)
            c.line(x + 15, y, x + 10, y + 3)
            c.line(x + 15, y, x + 10, y - 3)
        a, b = lefts[0] + box / 2, lefts[-1] + box / 2
        c.lines([(b, top - 43, b, top - 55), (b, top - 55, a, top - 55),
                 (a, top - 55, a, top - 43), (a, top - 43, a - 3, top - 48),
                 (a, top - 43, a + 3, top - 48)])
        c.setFillColor(MUTED)
        c.setFont(REGULAR, 9)
        c.drawCentredString(W / 2, top - 69, "Read the updated state after 12 physics steps")
        self.y -= 84

    def end(self):
        self.canvas.showPage()


def show_pct(row):
    out = f"{row['success_pct']:.1f}%"
    if row["success_sd_pct"] is not None:
        out += f" ± {row['success_sd_pct']:.1f} pp"
    return out


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plain", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results_refined"))
    parser.add_argument("--pdf", type=Path, default=Path("reaching_report.pdf"))
    args = parser.parse_args()
    summary = read_json(args.out / "summary.json")
    collection = read_json(args.out / "collection.json")
    runtime = read_json(args.out / "runtime.json")
    cfg = read_json(args.out / "settings.json")
    if cfg["backend"] != "bullet" or cfg["quick"] or cfg["variant"] != "mask_joint_velocities":
        parser.error("This report is for the full refined PyBullet benchmark.")
    rows = summary["metrics"]
    get = lambda suite, kind, demos: next(
        r for r in rows if (r["suite"], r["kind"], r["demos"]) == (suite, kind, demos))
    main_mlp, ood_mlp = (get(s, "mlp", 350) for s in ("main", "ood"))
    main_lin, ood_lin = (get(s, "linear_mask", 350) for s in ("main", "ood"))
    main_raw = get("main", "raw_mlp", 350)
    initial = read_json(args.plain / "models" / "mlp_350_642.json")
    raw_val = next(r for r in initial["history"] if r["epoch"] == initial["selected_epoch"])
    repaired = read_json(args.out / "models" / "mlp_350_642.json")
    fixed_val = next(r for r in repaired["history"] if r["epoch"] == repaired["selected_epoch"])
    r = Report(args.pdf)

    r.page("Task and control")
    r.title("Learning Robot Arm Reaching<br/>from Demonstrations")
    r.par("Zachary Hamilton", 12, 16, 14, color=MUTED)
    r.heading("Goal and result")
    r.par(f"The task was to learn a controller for a simulated Franka Panda arm from an "
          f"expert's examples, then test whether it could reach new targets. With 350 "
          f"training demonstrations, the final neural policy averaged "
          f"<b>{main_mlp['success_pct']:.1f}%</b> success on new in-workspace cases and "
          f"<b>{ood_mlp['success_pct']:.1f}%</b> in a separate target region. "
          f"The original network did not work in closed loop. Removing joint velocity "
          f"from the learned mapping made the difference.")
    r.heading("Robot and simulator")
    r.par("The arm is fixed to the floor, with seven revolute joints and the flange as "
          "the end effector. The task is position-only reaching: no gripper, camera, or "
          "orientation requirement. The measured runs used PyBullet, with 240 Hz physics "
          "and 20 Hz control. The target marker is visual only.")
    r.loop()
    r.heading("Expert and learned controllers")
    r.par("The expert computes the translational Jacobian <i>J</i> from the URDF and "
          "uses damped least squares to turn target error <i>e</i> into joint velocities: "
          "<i>J</i><super>T</super>(<i>J J</i><super>T</super> + "
          "0.035<super>2</super><i>I</i>)<super>-1</super>(2.5<i>e</i>). "
          "It scales the vector to respect the 0.5 rad/s cap. The learned policies also "
          "have that cap.")
    r.par("The original observation has seven angles, seven velocities, and three "
          "components of target error. The linear model fits least squares. The neural "
          "model uses two 128-unit ReLU layers and seven outputs, trained with Adam "
          "and mean squared error on the expert commands. No reward or expert takeover "
          "is used during a learned rollout.")
    r.end()

    r.page("Experimental design")
    r.title("Data and evaluation")
    r.heading("Demonstrations and splits")
    r.par(f"The expert produced <b>{sum(collection['episodes'].values())} complete "
          f"successful reaches</b> ({collection['steps']:,} state-action pairs). "
          f"Each split uses different starting configurations and targets. All steps "
          f"from an episode stay together, and feature normalization is fit to the "
          f"training subset only.")
    r.table([
        ["Demonstration split", "Episodes", "Use"],
        ["Training", "350", "Fit both learned controllers"],
        ["Validation", "75", "Check action prediction error"],
        ["Test", "75", "Measure held-out action error, not control success"],
    ], [139, 65, BODY - 204])
    r.par("Training subsets of 50, 150, and 350 are nested. Each size has five seeds "
          "(642-646) for weight initialization and minibatch order. Every ten epochs, "
          "12 separate validation reaches determine checkpoint choice: more successes "
          "first, then lower final error, then lower action MSE. Training stops after "
          "two checks without improvement or 60 epochs.")
    r.heading("Why mask velocity?")
    r.par(f"For seed 642 with 350 demonstrations, the original checkpoint predicted "
          f"expert actions with a validation RMSE of {raw_val['val_mse']**0.5:.3f} rad/s, "
          f"yet succeeded in {raw_val['val_successes']}/{raw_val['val_trials']} validation "
          f"rollouts. Replacing the seven normalized velocities with zeros kept the "
          f"network width and the 17-value interface unchanged, but left only ten active "
          f"inputs. This matches what the expert actually uses. The same seed then "
          f"completed {fixed_val['val_successes']}/{fixed_val['val_trials']} validation reaches. "
          f"A linear model with the same mask controls for this change.")
    r.heading("Final tests")
    r.par("After choosing the mask on validation, the follow-up used fresh start/target "
          "pairs and froze all checkpoints before testing. All controllers used the "
          "same 100 in-workspace pairs and 50 pairs in a reserved region. The main "
          "targets use y from -0.21 to 0.20 m; the reserved region uses y from 0.22 "
          "to 0.33 m and is absent from the demonstrations. Neither suite is "
          "filtered by expert success.")
    r.par("A reach must stay within 2 cm for 0.5 s at 20 Hz, within a 5 s episode. "
          "Any moving-link contact detected on a physics step, a joint-limit hit, or "
          "a timeout is a failure. Time to reach includes the hold. Final distance "
          "includes failures.")
    r.end()

    r.page("Measured benchmark")
    r.title("Results on fresh targets")
    kinds = [("expert", 0, "Jacobian expert"), ("linear", 350, "Linear, all inputs"),
             ("linear_mask", 350, "Linear, velocity masked"),
             ("raw_mlp", 350, "Neural, all inputs"),
             ("mlp", 350, "Neural, velocity masked")]
    for suite, heading in (("main", "In-workspace: 100 start/target pairs"),
                           ("ood", "Held-out region: 50 start/target pairs")):
        r.heading(heading)
        data = [["Controller", "Success", "Final (cm)", "Time (s)", "Contact"]]
        for kind, n, label in kinds:
            row = get(suite, kind, n)
            seconds = "n/a" if row["time_success_s"] is None else f"{row['time_success_s']:.2f}"
            data.append([label, show_pct(row), f"{row['final_error_cm']:.2f}", seconds,
                         f"{row['collision_pct']:.1f}%"])
        r.table(data, [157, 116, 77, 74, BODY - 424], highlight=True)
    r.par("Learned controllers in the tables use 350 demonstrations. Neural values are "
          "averages over five seeds; the success spread is sample SD in percentage points. "
          "Time is averaged only over successful runs.", size=9.5, lead=12, after=6, color=MUTED)
    r.figure(args.out / "success_by_demos.png",
             "Figure 1. Masked neural policy success versus demonstration count. Error bars "
             "show one sample SD across seeds; dashed/dotted lines are fixed baselines.",
             max_h=171)
    r.end()

    r.page("Interpretation and limits")
    r.title("What changed in closed loop")
    r.figure(args.out / "matched_trajectories.png",
             "Figure 2. First preselected case in each suite, comparing the expert, masked "
             "linear model, and masked neural model (seed 642). Top: x-y projection; "
             "star = target, square = start. Bottom: full 3D error and the 2 cm threshold.",
             max_h=270)
    gap = main_mlp["success_pct"] - ood_mlp["success_pct"]
    r.par(f"With the same velocity mask, the linear baseline succeeded in "
          f"{main_lin['success_pct']:.0f}% of in-workspace and "
          f"{ood_lin['success_pct']:.0f}% of reserved-region cases. The neural model "
          f"learned a substantially better mapping, but still lost {gap:.1f} percentage "
          f"points in the reserved region. The expert remained the strongest controller. "
          f"The all-input network's {main_raw['success_pct']:.0f}% success on the fresh "
          f"in-workspace tests shows why offline action error is not enough.")
    r.heading("Limitations")
    r.par(f"These are simulation results from {runtime['engine']}. Gazebo Harmonic "
          f"installed and its world file validated, but restricted local networking "
          f"prevented a server run here. The included Gazebo adapter has not been "
          f"validated end to end, and no ROS 2 or hardware results are claimed. The "
          f"held-out region is one small shift in an otherwise empty scene.")
    r.heading("References")
    r.par("Mandlekar et al. (2022), <i>What Matters in Learning from Offline Human "
          "Demonstrations for Robot Manipulation</i>, CoRL, pp. 1678-1690. "
          "Motivates rollout evaluation; this experiment uses controller-generated "
          "examples for a single task. "
          '<link href="https://proceedings.mlr.press/v164/mandlekar22a.html" color="#00696d">Paper</link>.',
          size=9.2, lead=12, after=5)
    r.par("Jang et al. (2022), <i>BC-Z: Zero-Shot Task Generalization with Robotic "
          "Imitation Learning</i>, CoRL, pp. 991-1002. Tests unseen tasks; this project "
          "tests new positions within one task with numerical observations. "
          '<link href="https://proceedings.mlr.press/v164/jang22a.html" color="#00696d">Paper</link>.',
          size=9.2, lead=12, after=0)
    r.end()
    r.canvas.save()


if __name__ == "__main__":
    main()

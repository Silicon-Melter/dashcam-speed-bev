"""Build the 3-page deck (no cover page): 1 research summary, 2 architecture with tensor dims, 3 test outputs.

python scripts/make_slides.py [--metrics runs/nb/final/test_metrics.json] [--figs runs/nb/final/test] [--out runs/nb/final/slides.pptx]
Slides 2-3 read the figures written by speed_prediction.ipynb (input_example.png, <figs>_overall.png, <figs>_error.png)
and its metrics json.
A figure that is missing (e.g. on a machine without data/ and runs/) becomes a labelled placeholder box.
"""
import argparse
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.dml import MSO_LINE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.45)
DARK, ACCENT, GREY = RGBColor(0x20, 0x20, 0x20), RGBColor(0x1F, 0x5F, 0x9F), RGBColor(0x60, 0x60, 0x60)

# layer, output tensor, note
LAYERS = [
    ("Input: 9 BEV road frames\n(offsets -8..+8)", "9 x 196 x 240", "26 m x 12 m of road,\n0.1 m x 0.05 m cells"),
    ("Stem: Conv 4x4 /4 + LN", "96 x 49 x 60", "TSN init from RGB stem"),
    ("Stage 1: 3 ConvNeXt blocks", "96 x 49 x 60", "7x7 dw conv, LN,\nMLP x4, GELU"),
    ("Downsample + Stage 2: 3 blocks", "192 x 24 x 30", ""),
    ("Downsample + Stage 3: 9 blocks", "384 x 12 x 15", ""),
    ("Downsample + Stage 4: 3 blocks", "768 x 6 x 7", ""),
    ("Global average pool + LN", "768", ""),
    ("Linear 768 -> 1", "1", "speed / 10"),
]


def text(slide, left, top, width, height, lines, size=14, bold_first=False, color=DARK, align=PP_ALIGN.LEFT):
    """lines: list of str or (str, size, bold) tuples; one paragraph each."""
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ln in enumerate(lines):
        s, sz, b = ln if isinstance(ln, tuple) else (ln, size, bold_first and i == 0)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text, r.font.size, r.font.bold, r.font.color.rgb = s, Pt(sz), b, color
    return tb


def picture(slide, path, left, top, width, height, what, fit="width"):
    """Insert the image at path scaled to `fit` (aspect kept), or a dashed width x height placeholder naming the figure."""
    if os.path.exists(path):
        return slide.shapes.add_picture(path, left, top, **{fit: width if fit == "width" else height})
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    box.fill.background()
    box.line.color.rgb, box.line.dash_style = GREY, MSO_LINE.DASH
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f"[figure: {what}]\n{os.path.relpath(path, ROOT)} not found; run the notebook (section 7b) or speed.final_eval first"
    r.font.size, r.font.color.rgb = Pt(12), GREY
    return box


def title(slide, s):
    text(slide, MARGIN, Inches(0.25), W - 2 * MARGIN, Inches(0.6), [(s, 22, True)], color=ACCENT)


def slide_summary(prs, met, held):
    """held: dict with val_ms, oof_ms (held-out RMSE of the final recipe) and members (count)."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Ego speed from a front camera: summary of the research")
    rm, rk = met["rmse_ms"], met["rmse_kmh"]
    left = [
        ("Problem and data", 18, True),
        "comma2k19 (Honda Civic), 20 fps, 1200 frames per segment: 60 training, 8 validation, 8 test segments.",
        "Target car_speed_km_h = mean of the 4 wheel speeds (checked: label agrees with GPS-derived speed to 0.8 %).",
        "Camera re-mounted three times; only 3 of 60 training segments share the validation/test mount.",
        "",
        ("What was tried (6-fold drive-grouped CV on the 60 training segments, out-of-fold = OOF)", 18, True),
        "1. Analytic flow geometry baseline (RAFT optical flow, focus of expansion, flat road): 1.5-3 m/s.",
        "2. CNN on stacked RAFT flow fields: OOF 3.0, validation 0.80 m/s.",
        "3. Bird's-eye-view (BEV) road warp of raw frames (f = 910 px, camera height 1.22 m), stack of 9 frames "
        "-> ConvNeXt-Tiny: OOF 2.36, validation 0.54 m/s. Scale and motion become metric.",
        "4. Synthetic vehicles pasted into the BEV (occlusion): OOF 1.60 m/s. Zero-motion samples: stopped-frame "
        "OOF RMSE 5.4 -> 0.17 m/s. Both together: OOF 1.21. Attention pooling: worse, dropped.",
        "5. Anti-aliased BEV cache and 8 epochs instead of 4 (12 was no better): OOF 1.03, validation 0.47 m/s raw.",
        "6. Per-segment Savitzky-Golay smoothing, window 241 frames = 12 s, chosen by a 1-SE rule on OOF + "
        "validation: validation 0.34 m/s. Every change was adopted only on a paired per-segment bootstrap.",
    ]
    text(s, MARGIN, Inches(1.0), Inches(7.9), Inches(6.0), left, size=15)
    right = [
        ("Result on the 8 test segments (9,600 frames)", 18, True),
        (f"RMSE {rk:.2f} km/h = {rm:.3f} m/s", 22, True),
        f"raw per-frame model output: {met.get('rmse_raw_ms', float('nan')) * 3.6:.2f} km/h",
        f"stopped frames {met['rmse_stopped_ms'] * 3.6:.2f} km/h, moving frames {met['rmse_moving_ms'] * 3.6:.2f} km/h",
        "",
        ("Held-out estimates before the test", 16, True),
        f"validation (8 segments, models not trained on them): {held['val_ms'] * 3.6:.2f} km/h ({held['val_ms']:.3f} m/s)",
        f"out-of-fold over 60 training segments: {held['oof_ms'] * 3.6:.2f} km/h ({held['oof_ms']:.3f} m/s)",
        "",
        ("Final model", 16, True),
        f"{held['members']} ConvNeXt-Tiny members (seeds), trained on training + validation,",
        "flip test-time augmentation, mean of members, SG smoothing per segment.",
        "Inputs at inference: images only.",
    ]
    text(s, Inches(8.5), Inches(1.0), W - Inches(8.5) - MARGIN, Inches(6.0), right, size=14)
    return s


def slide_architecture(prs, figs_dir):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Architecture: 9-frame bird's-eye-view road stack -> ConvNeXt-Tiny regressor")
    fig = os.path.join(figs_dir, "input_example.png")
    picture(s, fig, MARGIN, Inches(0.95), width=Inches(8.4), height=Inches(2.89),
            what="camera frame, its BEV warp and the 9-frame stack")
    text(s, Inches(9.0), Inches(0.95), Inches(3.9), Inches(2.9), [
        ("Input construction", 14, True),
        "Each frame is warped to a top-down view of the road: Z 6.5-26 m ahead (0.1 m rows), X +-6 m (0.05 m "
        "columns), using the per-segment focus of expansion from optical flow. Ground motion in this view is "
        "metric: a road point moves v x 0.05 s per frame wherever it is in the image.",
        "9 warped grayscale frames at offsets -8, -4, -2, -1, 0, 1, 2, 4, 8 are the 9 input channels.",
    ], size=11)
    # dimension chain
    n = len(LAYERS)
    bw, gap, top = (W - 2 * MARGIN - Inches(0.25) * (n - 1)) / n, Inches(0.25), Inches(4.25)
    for i, (name, dim, note) in enumerate(LAYERS):
        left = MARGIN + i * (bw + gap)
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, bw, Inches(1.25))
        box.fill.solid()
        box.line.color.rgb = ACCENT
        box.fill.fore_color.rgb = RGBColor(0xE8, 0xF0, 0xF8) if i else RGBColor(0xFF, 0xF2, 0xDD)
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text, r.font.size, r.font.color.rgb = name, Pt(10), DARK
        text(s, left, top + Inches(1.3), bw, Inches(0.4), [(dim, 12, True)], color=ACCENT, align=PP_ALIGN.CENTER)
        if note:
            text(s, left, top + Inches(1.65), bw, Inches(0.6), [note], size=9, color=GREY, align=PP_ALIGN.CENTER)
        if i:
            c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, left - gap, top + Inches(0.62), left, top + Inches(0.62))
            c.line.color.rgb, c.line.width = ACCENT, Pt(1.5)
    text(s, MARGIN, Inches(6.55), W - 2 * MARGIN, Inches(0.8), [
        ("Training (27.8 M parameters)", 12, True),
        "MSE on speed/10, AdamW 3e-4, wd 0.05, cosine, 8 epochs, batch 64, EMA 0.999, bf16; ImageNet-12k weights; "
        "5 seeds trained on all 68 labelled segments (training + validation), 28 min each on one RTX 3070.",
        "Augmentation: horizontal flip, +-8/4 px shift, synthetic vehicles pasted into the BEV, zero-motion samples. "
        "Inference: mean of members and their flipped inputs, then per-segment Savitzky-Golay smoothing.",
    ], size=10)
    return s


def slide_outputs(prs, met, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rm, rk = met["rmse_ms"], met["rmse_kmh"]
    title(s, f"Test outputs: RMSE {rk:.2f} km/h ({rm:.3f} m/s) over all {met['n_frames']:,} test frames")
    picture(s, f"{figs}_overall.png", MARGIN, Inches(1.0), width=Inches(8.6), height=Inches(3.32),
            what="predicted vs real speed over all 9,600 test frames, segments drawn separately")
    picture(s, f"{figs}_error.png", MARGIN, Inches(4.45), width=Inches(8.6), height=Inches(2.27),
            what="per-frame error and rolling RMSE over all 9,600 test frames, overall RMSE line")
    rows = [("segment", "RMSE km/h", "bias km/h")] + [(str(k), f"{v['rmse_ms'] * 3.6:.2f}", f"{v['bias_ms'] * 3.6:+.2f}")
                                                     for k, v in sorted(met["per_segment"].items(), key=lambda kv: int(kv[0]))]
    rows.append(("all", f"{rk:.2f}", f"{met['bias_ms'] * 3.6:+.2f}"))
    tbl = s.shapes.add_table(len(rows), 3, Inches(9.3), Inches(0.95), Inches(3.6), Inches(0.28) * len(rows)).table
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = v
            for p in cell.text_frame.paragraphs:
                p.font.size, p.font.bold = Pt(10), i in (0, len(rows) - 1)
    text(s, Inches(9.3), Inches(0.95) + Inches(0.28) * len(rows) + Inches(0.15), Inches(3.6), Inches(1.6), [
        "Top: predicted (orange) vs real (black) speed over all test frames, segments side by side (not joined). "
        "Bottom: absolute per-frame error over all test frames in order, with a 100-frame rolling RMSE and the "
        "overall RMSE line.",
        f"RMSE = sqrt(mean((pred - real)^2)) over all {met['n_frames']:,} frames in km/h; 1 m/s = 3.6 km/h.",
    ], size=10, color=GREY)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=os.path.join(ROOT, "runs", "nb", "final", "test_metrics.json"))
    ap.add_argument("--figs", default=os.path.join(ROOT, "runs", "nb", "final", "test"), help="prefix of the final_eval figures")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "nb", "final", "slides.pptx"))
    ap.add_argument("--val_ms", type=float, required=True, help="held-out validation RMSE (m/s) of the final recipe, after smoothing")
    ap.add_argument("--oof_ms", type=float, required=True, help="out-of-fold RMSE (m/s) of the final recipe, after smoothing")
    ap.add_argument("--members", type=int, required=True)
    a = ap.parse_args()
    met = json.load(open(a.metrics))
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    slide_summary(prs, met, {"val_ms": a.val_ms, "oof_ms": a.oof_ms, "members": a.members})
    slide_architecture(prs, os.path.dirname(a.figs))
    slide_outputs(prs, met, a.figs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    prs.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()

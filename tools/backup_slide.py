"""Backup slide: leave-one-out of A + B + C (ViT-B/16 only) and why SigLIP2 is not in the main method.
  python tools/backup_slide.py   -> docs/backup_leave_one_out.pptx   (reads results/one_encoder.json)
"""
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, "results", "one_encoder.json")))
DS = [("voc07", "VOC07"), ("voc12", "VOC12"), ("coco", "COCO"), ("nus", "NUS-WIDE")]
ROWS = [("A  whole part (bank + context subtraction + [CLS] head)", "no_A"), ("      patch bank (and context subtraction)", "no_bank"),
        ("      self-trained [CLS] head", "no_head"), ("B  whole part (context subtraction + evidence scaling)", "no_B"),
        ("      context subtraction only", "no_cs"), ("      evidence scaling only", "no_es"),
        ("C  class descriptions and prompts", "no_C")]
INK, RED, GREY, BLUE = RGBColor(0x22, 0x22, 0x22), RGBColor(0xB0, 0x2A, 0x2A), RGBColor(0x88, 0x88, 0x88), RGBColor(0x1F, 0x4E, 0x8C)

p = Presentation()
p.slide_width, p.slide_height = Inches(13.333), Inches(7.5)
s = p.slides.add_slide(p.slide_layouts[6])


def text(x, y, w, h, runs, size=14, bold=False, color=INK, align=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, r in enumerate(runs if isinstance(runs, list) else [runs]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if align:
            para.alignment = align
        para.space_after = Pt(6)
        run = para.add_run()
        run.text = r
        run.font.size, run.font.bold, run.font.color.rgb, run.font.name = Pt(size), bold, color, "Calibri"
    return tb


text(0.5, 0.3, 12.3, 0.7, "Backup: every part of A + B + C is needed", 30, True)
text(0.5, 0.95, 12.3, 0.5, "Test mAP change when one part is removed from A + B + C and everything else is re-selected on train labels (ViT-B/16 only, no SigLIP2).", 14, color=GREY)

# table
cols = ["Removed from A + B + C"] + [n for _, n in DS]
tbl = s.shapes.add_table(len(ROWS) + 2, 5, Inches(0.5), Inches(1.65), Inches(7.6), Inches(4.4)).table
tbl.columns[0].width = Inches(4.0)
for j in range(1, 5):
    tbl.columns[j].width = Inches(0.9)


def cell(i, j, t, bold=False, color=INK, align=PP_ALIGN.RIGHT, fill=None):
    c = tbl.cell(i, j)
    c.text = ""
    r = c.text_frame.paragraphs[0].add_run()
    r.text = t
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(12), bold, color, "Calibri"
    c.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT if j == 0 else align
    c.fill.solid()
    c.fill.fore_color.rgb = fill or RGBColor(0xFF, 0xFF, 0xFF)


for j, h in enumerate(cols):
    cell(0, j, h, True, RGBColor(0xFF, 0xFF, 0xFF), fill=BLUE)
cell(1, 0, "A + B + C, test mAP", True, fill=RGBColor(0xEE, 0xF2, 0xF8))
for j, (k, _) in enumerate(DS, 1):
    cell(1, j, f"{R[k]['abc1']['test']:.2f}", True, fill=RGBColor(0xEE, 0xF2, 0xF8))
for i, (label, step) in enumerate(ROWS, 2):
    top = not label.startswith(" ")
    cell(i, 0, label.strip() if top else "    " + label.strip(), top)
    for j, (k, _) in enumerate(DS, 1):
        r = R[k][step]
        d, lo, hi = r["d_main"], r["lo_main"], r["hi_main"]
        zero = lo <= 0 <= hi
        cell(i, j, f"{d:+.2f}".replace("-", "\u2212"), top, GREY if zero else RED)
text(0.5, 6.15, 7.6, 0.9, ["Grey: the 95% paired-bootstrap CI contains 0. Context subtraction is a no-op on NUS-WIDE (same configuration is selected).",
                           "Source: results/one_encoder.json (python -m piaa_ext.one_encoder)."], 11, color=GREY)

# right: why not SigLIP2
text(8.5, 1.65, 4.4, 0.5, "Why SigLIP2 is not in the main method", 18, True, BLUE)
text(8.5, 2.2, 4.4, 4.8, [
    "1. It is not specific to PIAA. Scoring the whole image with SigLIP2 can be added to almost any method, so it does not test our idea.",
    "2. It needs a second, much larger encoder (SigLIP2-SO400M). Part of its gain may come from that encoder: PIAA with EVA02-L/14 already reaches 80.1 on COCO, and ours with SigLIP2 reaches 80.17.",
    "3. It costs 1.4x PIAA (A + B + C alone is about 1x).",
    "So A + B + C, which only uses PIAA's own ViT-B/16, is our main result. SigLIP2 scoring is reported as an extra: 94.96 / 94.71 / 80.17 / 55.56 mAP."], 13)
p.save(os.path.join(ROOT, "docs", "backup_leave_one_out.pptx"))
print("saved")

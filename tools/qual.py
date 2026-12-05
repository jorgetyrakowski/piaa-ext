"""Shared helpers for the qualitative figures and analyses: saved predictions, COCO geometry, per-image top-k,
patch-evidence maps (PIAA single view vs our 60 crops), CLIP [CLS] attention and plotting overlays."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from piaa_ext.bank import GDA_T, sub  # noqa: E402
from piaa_ext.config import CACHE, DATA_ROOT, UPSTREAM_LEARN_TEMP  # noqa: E402
from piaa_ext.crops import GRIDS, SETS, build_heads, grid_crops  # noqa: E402
from piaa_ext.data import SPLITS, read_split  # noqa: E402
from piaa_ext.encoders import patch_features  # noqa: E402
from piaa_ext.metrics import ap_per_class  # noqa: E402

PRED = os.environ.get("PIAA_PRED", os.path.join(CACHE, "preds_final"))
GREEN, RED = "#1b7a2f", "#c0262d"
R = 448  # canvas resolution of the evidence maps over the full frame (normalised coordinates)
# final configuration of each dataset (results/final_report.json): patch text and bank of the "ours" maps
FINAL_HEAD = {"coco": "fmb0.5_mix", "nus": "fmb0_mix", "voc07": "fmb0.5_single", "voc12": "fmb0.5_single"}


def load(ds):
    d = torch.load(os.path.join(PRED, f"{ds}.pt"))
    return d["preds"]["B0"].float(), d["preds"]["ladder:es"].float(), d["y"].bool()


def topk_sets(s, y):
    k = y.sum(1)
    order = s.argsort(1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(s.shape[1]).expand_as(order))
    inside = rank < k[:, None]  # [N,C] class is in the image's top-k
    rec = (inside & y).sum(1).float() / k.clamp(min=1)
    mrr = ((1.0 / (rank.float() + 1)) * y).sum(1) / k.clamp(min=1)
    return inside, rec, mrr


def pick(gain, tie, ok):
    score = torch.where(ok, gain * 100 + tie, torch.full_like(gain, -1e9))
    assert score.max() > -1e8, "no eligible image"
    return int(score.argmax())


def coco_boxes(img_ids, cls):
    ann = json.load(open(os.path.join(DATA_ROOT, "coco", "annotations", "instances_val2014.json")))
    cat = sorted(c["id"] for c in ann["categories"])
    want = {(i, cat[c]) for i, c in zip(img_ids, cls)}
    out = {}
    for a in ann["annotations"]:
        if (a["image_id"], a["category_id"]) in want:
            out.setdefault((a["image_id"], a["category_id"]), []).append(a["bbox"])
    return {k: v for k, v in out.items()}, cat


def coco_info():
    """per (image, class): largest instance area relative to the image, and whether some instance has its box
    centre inside the centre square; per image: shorter side in pixels."""
    amax, inside = coco_geometry()
    ann = json.load(open(os.path.join(DATA_ROOT, "coco", "annotations", "instances_val2014.json")))
    wh = {im["id"]: (im["width"], im["height"]) for im in ann["images"]}
    ids, _ = read_split("coco_test")
    W = torch.tensor([wh[int(i.split("_")[-1])][0] for i in ids], dtype=torch.float64)
    H = torch.tensor([wh[int(i.split("_")[-1])][1] for i in ids], dtype=torch.float64)
    return amax / (W * H)[:, None], inside, torch.minimum(W, H)


def image_min_sides(ds):
    ids, _ = read_split(f"{ds}_test")
    root = os.path.join(DATA_ROOT, SPLITS[f"{ds}_test"][1])
    cache = os.path.join(CACHE, f"min_side_{ds}_test.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    out = []
    for i in ids:
        try:
            with Image.open(os.path.join(root, i + ".jpg")) as im:
                out.append(min(im.size))
        except Exception:
            out.append(0)
    out = torch.tensor(out)
    torch.save(out, cache)
    return out


def top(s, k, names):
    return [names[j] for j in s.argsort(descending=True)[:int(k)]]


def zoom_inset(ax, im, b, frac=0.42):
    """magnified view of box b (x, y, w, h) in a corner of the image axes, away from the box."""
    W, H = im.size
    side = max(b[2], b[3]) * 1.8
    side = max(side, 0.12 * min(W, H))
    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    x0, y0 = max(0, min(W - side, cx - side / 2)), max(0, min(H - side, cy - side / 2))
    crop = im.crop((int(x0), int(y0), int(x0 + side), int(y0 + side)))
    right = cx < W / 2
    top_ = cy > H / 2
    pos = [1 - frac - 0.02 if right else 0.02, 1 - frac - 0.02 if top_ else 0.02, frac, frac]
    ins = ax.inset_axes(pos)
    ins.imshow(crop)
    ins.add_patch(mpatches.Rectangle((b[0] - int(x0), b[1] - int(y0)), b[2], b[3], fill=False, ec="#00e5ff", lw=1.0))
    ins.set_xticks([]); ins.set_yticks([])
    for sp_ in ins.spines.values():
        sp_.set_edgecolor("white"); sp_.set_linewidth(1.5)


def coco_geometry():
    ann = json.load(open(os.path.join(DATA_ROOT, "coco", "annotations", "instances_val2014.json")))
    cat_idx = {cid: i for i, cid in enumerate(sorted(c["id"] for c in ann["categories"]))}
    wh = {im["id"]: (im["width"], im["height"]) for im in ann["images"]}
    ids, _ = read_split("coco_test")
    row = {int(s.split("_")[-1]): r for r, s in enumerate(ids)}
    N, C = len(ids), len(cat_idx)
    amax = np.zeros((N, C))
    inside = np.zeros((N, C), dtype=bool)  # some instance has its box centre inside the centre square
    for a in ann["annotations"]:
        r = row.get(a["image_id"])
        if r is None:
            continue
        c = cat_idx[a["category_id"]]
        amax[r, c] = max(amax[r, c], a["area"])
        W, H = wh[a["image_id"]]
        s = min(W, H)
        x0, y0 = (W - s) / 2, (H - s) / 2
        bx, by, bw, bh = a["bbox"]
        cx, cy = bx + bw / 2, by + bh / 2
        if x0 <= cx <= x0 + s and y0 <= cy <= y0 + s:
            inside[r, c] = True
    return torch.from_numpy(amax), torch.from_numpy(inside)


def ap_subset(scores, y, mask):
    """AP per class with positives restricted to mask (negatives untouched); NaN if no positive."""
    s = scores.clone()
    yy = y.clone()
    drop = (y == 1) & ~mask
    s[drop] = -1e9  # dropped positives sink to the bottom and are labelled negative -> remove their effect:
    yy[drop] = 0
    # pushing them to -inf as negatives does not change precision at any positive above them
    return ap_per_class(s, yy)


def place(canvas, m, x0, y0, x1, y1):
    """max-paste a [h,w] map onto the normalised region [x0,x1] x [y0,y1] of the canvas."""
    a, b = int(round(y0 * R)), int(round(y1 * R))
    c, d = int(round(x0 * R)), int(round(x1 * R))
    if b <= a or d <= c:
        return
    mm = F.interpolate(m[None, None], size=(b - a, d - c), mode="bilinear", align_corners=False)[0, 0]
    canvas[a:b, c:d] = torch.maximum(canvas[a:b, c:d], mm)


@torch.no_grad()
def clip_attention(cm, cpre, img):
    """last-layer attention of CLIP ViT-B/16's [CLS] token over the 14x14 patches (mean over heads); CLIP's own
    preprocessing (224 px centre crop), so it also covers only the centre square."""
    blk = cm.visual.transformer.resblocks[-1]
    got = {}
    h = blk.register_forward_pre_hook(lambda m, inp: got.__setitem__("x", inp[0]))
    cm.encode_image(cpre(img).unsqueeze(0).cuda().type(cm.dtype))
    h.remove()
    x = blk.ln_1(got["x"])  # [L, 1, D]
    at = blk.attn
    q, k, _ = F.linear(x, at.in_proj_weight, at.in_proj_bias).chunk(3, -1)
    L, D, nh = x.shape[0], x.shape[-1], at.num_heads
    q = q[:, 0].view(L, nh, D // nh).transpose(0, 1).float()
    k = k[:, 0].view(L, nh, D // nh).transpose(0, 1).float()
    a = torch.softmax(q @ k.transpose(1, 2) / (D // nh) ** 0.5, -1)[:, 0, 1:].mean(0)  # [196]
    return a.view(14, 14)


@torch.no_grad()
def maps(model, img, heads, c):
    W, H = img.size
    s = min(W, H)
    cx0, cy0 = (W - s) / 2 / W, (H - s) / 2 / H  # centre square in normalised full-frame coordinates
    cw, ch = s / W, s / H
    piaa = torch.full((R, R), float("nan"), device="cuda")
    ours = torch.zeros((R, R), device="cuda")
    for name in ("centre", "squash"):
        x = SETS[name](img).unsqueeze(0).cuda()
        v = grid_crops(x)  # [30,3,224,224]
        f = patch_features(model, v)  # [30,196,D]
        Wu, bu, _ = heads["piaa"]
        Wf, bf, beta = heads["ours"]
        pf = F.softmax((sub(f, beta).half() @ Wf + bf).float() / GDA_T, -1)[..., c].view(-1, 14, 14)
        if name == "centre":
            pu = F.softmax((f[:1].half() @ Wu + bu).float() / GDA_T, -1)[..., c].view(14, 14)
            pm = torch.zeros((R, R), device="cuda")
            place(pm, pu, cx0, cy0, cx0 + cw, cy0 + ch)
            a, b, cc, d = int(round(cy0 * R)), int(round((cy0 + ch) * R)), int(round(cx0 * R)), int(round((cx0 + cw) * R))
            piaa[a:b, cc:d] = pm[a:b, cc:d]
        k = 0
        for g in GRIDS:
            for r in range(g):
                for q in range(g):
                    if name == "centre":
                        x0, y0 = cx0 + cw * q / g, cy0 + ch * r / g
                        x1, y1 = x0 + cw / g, y0 + ch / g
                    else:
                        x0, y0, x1, y1 = q / g, r / g, (q + 1) / g, (r + 1) / g
                    place(ours, pf[k], x0, y0, x1, y1)
                    k += 1
    return piaa.cpu().numpy(), ours.cpu().numpy(), (cx0, cy0, cw, ch)


def centre_map(m14, geom):
    """a 14x14 map of the centre square on the full-frame canvas (NaN outside)."""
    cx0, cy0, cw, ch = geom
    cv = torch.zeros((R, R), device=m14.device)
    place(cv, m14.float(), cx0, cy0, cx0 + cw, cy0 + ch)
    out = torch.full((R, R), float("nan"), device=m14.device)
    a, b, c, d = int(round(cy0 * R)), int(round((cy0 + ch) * R)), int(round(cx0 * R)), int(round((cx0 + cw) * R))
    out[a:b, c:d] = cv[a:b, c:d]
    return out.cpu().numpy()


def heads_for(ds):
    hp = os.path.join(CACHE, f"fig_heads_{ds}.pt")
    if os.path.exists(hp):
        return torch.load(hp)
    _, H, _ = build_heads(ds)
    h = {"piaa": H[f"up_single_T{UPSTREAM_LEARN_TEMP[ds]:g}"], "ours": H[FINAL_HEAD[ds]]}
    torch.save(h, hp)
    return h


def overlay(ax, img, m):
    W, H = img.size
    fin = m[~np.isnan(m)]
    lo, hi = float(np.percentile(fin, 50)), float(fin.max())
    v = np.clip((np.nan_to_num(m, nan=lo) - lo) / max(hi - lo, 1e-12), 0, 1)
    rgba = plt.get_cmap("inferno")(0.25 + 0.75 * v)
    rgba[..., 3] = 0.9 * v ** 0.8
    ax.imshow(rgba, extent=(0, W, H, 0), interpolation="bilinear")


def hatch_outside(ax, img, geom):
    W, H = img.size
    cx0, cy0, cw, ch = geom
    for (x0, y0, w, h) in ((0, 0, cx0 * W, H), ((cx0 + cw) * W, 0, W - (cx0 + cw) * W, H),
                           (0, 0, W, cy0 * H), (0, (cy0 + ch) * H, W, H - (cy0 + ch) * H)):
        if w > 1 and h > 1:
            ax.add_patch(mpatches.Rectangle((x0, y0), w, h, fill=True, fc="black", alpha=0.55, hatch="///", ec="white", lw=0))

"""A2: ProxyCLIP-style dense CLIP features (Lan et al., ECCV 2024), training-free.

The last CLIP block's attention is replaced by DINOv2 patch affinities ("proxy attention") applied to CLIP's
value embeddings; no residual / FFN in that block (ClearCLIP-style). DINOv2 ViT-B/14 runs at 196 px so its 14x14
token grid aligns 1:1 with CLIP ViT-B/16 at 224 px.

  feats = ProxyCLIP(device).encode(x_clip_normalised_224)   # [B,196,512], L2-normalised
"""
import timm
import torch
import torch.nn.functional as F

from . import clip as vclip

CLIP_MEAN = torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1)
CLIP_STD = torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1)
IN_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
IN_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


class ProxyCLIP(torch.nn.Module):
    def __init__(self, device="cuda", beta=1.2, gamma=3.0, vfm="vit_base_patch14_dinov2.lvd142m"):
        super().__init__()
        self.clip = vclip.load("ViT-B/16", device=device)[0].eval()
        self.vfm = timm.create_model(vfm, pretrained=True, img_size=196).to(device).eval().half()
        self.beta, self.gamma, self.device = beta, gamma, device

    @torch.no_grad()
    def vfm_feats(self, x):
        img = x * CLIP_STD.to(x) + CLIP_MEAN.to(x)
        img = F.interpolate(img.float(), size=(196, 196), mode="bicubic", align_corners=False, antialias=True)
        img = ((img - IN_MEAN.to(img)) / IN_STD.to(img)).half()
        t = self.vfm.forward_features(img)
        t = t[:, self.vfm.num_prefix_tokens:]  # [B,196,768]
        return F.normalize(t.float(), dim=-1)

    @torch.no_grad()
    def encode(self, x):
        v = self.clip.visual
        dt = v.conv1.weight.dtype
        h = v.conv1(x.to(dt)).flatten(2).permute(0, 2, 1)  # [B,196,W]
        cls = v.class_embedding.to(dt) + torch.zeros(h.shape[0], 1, h.shape[-1], dtype=dt, device=h.device)
        h = torch.cat([cls, h], 1) + v.positional_embedding.to(dt)
        h = v.ln_pre(h).permute(1, 0, 2)  # [L,B,W]
        for blk in v.transformer.resblocks[:-1]:
            h = blk(h)
        last = v.transformer.resblocks[-1]
        y = last.ln_1(h)[1:]  # patch tokens [196,B,W]
        W = last.attn.in_proj_weight
        bias = last.attn.in_proj_bias
        Wd = y.shape[-1]
        val = F.linear(y, W[2 * Wd:], bias[2 * Wd:]).permute(1, 0, 2)  # [B,196,W]
        f = self.vfm_feats(x)
        sim = f @ f.transpose(1, 2)  # [B,196,196]
        sim = (sim - sim.mean(dim=(1, 2), keepdim=True) * self.beta) * self.gamma  # per-image mean (batch-safe)
        sim[sim < 0] = float("-inf")
        A = torch.softmax(sim, -1)
        A = torch.nan_to_num(A, nan=0.0)
        out = A.to(val.dtype) @ val
        out = last.attn.out_proj(out)
        out = v.ln_post(out) @ v.proj
        return F.normalize(out.float(), dim=-1)

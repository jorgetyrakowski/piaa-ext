"""Row 0 (B0) component: SC-CLIP batch-independence fix (patches a loaded SC-CLIP model in place).

Upstream VisionTransformer.forward couples the images of a batch in three places:
  1. LOF outlier repair: the outlier indices of image 0 are applied to every image of the batch;
  2. custom_attn: `mid_simi - mean(mid_simi)` uses the mean over the whole batch;
  3. custom_attn: `mid_simi.repeat(num_heads, 1, 1)` is head-major while q/k/v are batch-major, so for B > 1
     head h of image b uses the similarity map of image (b * num_heads + h) mod B.
With B == 1 none of these matter: the fixed batched forward equals per-image forwards. Same FLOPs.
piaa_ext's in-tree `model.visual.batch_fix = True` fixes the same three couplings (mAP equal within +-0.03);
this patch is the exact code behind the B0 numbers in REPORT.md. It also stores the unmodified block-11 tokens
(`visual._block11`), which `shared_cls.py` reuses.

Usage: model = apply_batch_fix(piaa_ext.backbones.scclip.load("ViT-B/16", ...)[0].eval())
"""
import types

import torch
import torch.nn.functional as F

from piaa_ext.backbones.scclip.model import lof_pytorch


def _mean_interpolation(self, feature_map, masks):
    """masks: [B, 1, H, W] with 1 at the outlier positions of each image."""
    B, C, H, W = feature_map.shape
    kernel = torch.ones(C, 1, 3, 3, device=feature_map.device, dtype=feature_map.dtype)
    kernel[:, 0, 1, 1] = 0
    keep = 1 - masks
    neighbor_sum = F.conv2d(F.pad(feature_map * keep, (1, 1, 1, 1)), kernel, groups=C)
    valid = F.conv2d(F.pad(keep, (1, 1, 1, 1)), kernel[:1])
    mean_neighbors = neighbor_sum / valid.clamp_min(1)
    update = masks * (valid > 0).to(feature_map.dtype)
    return feature_map * (1 - update) + mean_neighbors * update


def _custom_attn(self, attn_layer, x, mid_simi):
    num_heads = attn_layer.num_heads
    _, bsz, embed_dim = x.size()
    head_dim = embed_dim // num_heads
    scale = head_dim ** -0.5
    q, k, v = F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)
    q = q.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    k = k.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    mid_simi = (mid_simi - mid_simi.mean(dim=(1, 2), keepdim=True)) * 3.0   # per-image mean
    mid_simi[mid_simi < 0.0] = float("-inf")
    mid_simi = mid_simi.repeat_interleave(num_heads, dim=0)                 # batch-major like q/k/v
    attn_weights = F.softmax(mid_simi, dim=-1)
    k_attn = torch.bmm(k, k.transpose(1, 2)) * scale
    attn_weights += F.softmax(k_attn, dim=-1)
    attn_weights /= 2
    attn_output = torch.bmm(attn_weights, v)
    attn_output = attn_output.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
    return attn_layer.out_proj(attn_output)


def _forward(self, x, return_all=False):
    B, nc, w, h = x.shape
    x = self.conv1(x)
    feat_w, feat_h = x.shape[-2], x.shape[-1]
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
    if x.shape[1] != self.positional_embedding.shape[0]:
        x = x + self.interpolate_pos_encoding(x, w, h).to(x.dtype)
    else:
        x = x + self.positional_embedding.to(x.dtype)
    x = self.ln_pre(x).permute(1, 0, 2)
    feats_list = []
    for idx, blk in enumerate(self.transformer.resblocks[:-1], start=1):
        x = blk(x)
        feats_list.append(x)
        if idx == len(self.transformer.resblocks) - 1:
            self._block11 = x  # unmodified trunk output -> shared_cls.py
            cls_token = x[:1, ...]
            outlier_indices, _ = lof_pytorch(x[1:, ...].permute(1, 0, 2), n_neighbors=30, contamination=0.05)
            if isinstance(outlier_indices, torch.Tensor):
                outlier_indices = [outlier_indices]
            masks = torch.zeros(B, 1, feat_w * feat_h, device=x.device, dtype=x.dtype)
            for i, oi in enumerate(outlier_indices):  # per-image outliers
                masks[i, 0, oi] = 1
            masks = masks.view(B, 1, feat_w, feat_h)
            fm = x[1:, :, :].permute(1, 2, 0).reshape(B, self.width, feat_w, feat_h)
            fm = self.mean_interpolation(fm, masks)
            x = fm.reshape(B, self.width, feat_w * feat_h).permute(2, 0, 1)

    feats = feats_list[self.pre_adjust_idx][1:, ...].clone()
    feats = feats.permute(1, 2, 0).reshape(B, self.width, feat_w, feat_h)
    feats = self.mean_interpolation(feats, masks)
    feats = feats.reshape(B, self.width, feat_w * feat_h).permute(2, 0, 1)
    feats = feats / feats.norm(dim=2, keepdim=True)
    before_simi = torch.matmul(feats.permute(1, 0, 2), feats.permute(1, 2, 0))
    mid_simi = before_simi.clone()
    before_simi[before_simi < self.beta] = 0.0
    x = self.adaptively_aggregate(x, before_simi)
    for blk in self.transformer.resblocks[-1:]:
        x = self.custom_attn(blk.attn, blk.ln_1(x), mid_simi=mid_simi) + self.res_cls * cls_token

    feats = feats_list[self.post_adjust_idx][1:, ...].clone()
    feats = feats / feats.norm(dim=2, keepdim=True)
    after_simi = torch.matmul(feats.permute(1, 0, 2), feats.permute(1, 2, 0))
    after_simi[after_simi < self.beta] = 0.0
    x = self.adaptively_aggregate(x, after_simi)

    re_feats = torch.zeros_like(feats_list[0])
    for i in range(self.multi_start_idx, self.multi_end_idx):
        re_feats += feats_list[i]
    cls_token = re_feats[:1, ...]
    blk = self.transformer.resblocks[-1]
    re_feats = self.custom_attn(blk.attn, blk.ln_1(re_feats[1:, ...]), mid_simi=mid_simi) + self.res_cls * cls_token
    re_feats = self.adaptively_aggregate(re_feats, after_simi)
    x += re_feats
    x = x.permute(1, 0, 2)
    if return_all:
        return self.ln_post(x) @ self.proj
    x = self.ln_post(x[:, 0, :])
    return x @ self.proj if self.proj is not None else x


def apply_batch_fix(model):
    v = model.visual
    v.forward = types.MethodType(_forward, v)
    v.custom_attn = types.MethodType(_custom_attn, v)
    v.mean_interpolation = types.MethodType(_mean_interpolation, v)
    return model

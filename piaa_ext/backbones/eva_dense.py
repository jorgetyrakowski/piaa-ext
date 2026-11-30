"""A3b: dense, training-free patch features from EVA02-CLIP (open_clip + timm Eva) with a ClearCLIP-style last block:
query-query self-attention, no residual, no FFN; then the trunk's final norm and the CLIP projection head.

  m = EvaDense("EVA02-B-16"); f = m.encode(x)   # x: CLIP-normalised 224 images -> [B, N_patches, D], L2-normalised
"""
import open_clip
import torch
import torch.nn.functional as F
from timm.layers import apply_rot_embed_cat

PRETRAINED = {"EVA02-L-14": "merged2b_s4b_b131k", "EVA02-B-16": "merged2b_s8b_b131k"}


class EvaDense(torch.nn.Module):
    def __init__(self, name="EVA02-B-16", device="cuda", attn="qq"):
        super().__init__()
        self.model = open_clip.create_model_and_transforms(name, pretrained=PRETRAINED[name], device=device)[0].eval()
        self.attn_mode = attn

    def _qkv(self, a, h):
        B, N, C = h.shape
        if a.qkv is not None:
            if a.q_bias is None:
                qkv = a.qkv(h)
            else:
                bias = torch.cat((a.q_bias, a.k_bias, a.v_bias))
                qkv = a.qkv(h) + bias if a.qkv_bias_separate else F.linear(h, a.qkv.weight, bias)
            q, k, v = qkv.reshape(B, N, 3, a.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            q = a.q_proj(h).reshape(B, N, a.num_heads, -1).transpose(1, 2)
            k = a.k_proj(h).reshape(B, N, a.num_heads, -1).transpose(1, 2)
            v = a.v_proj(h).reshape(B, N, a.num_heads, -1).transpose(1, 2)
        return a.q_norm(q), a.k_norm(k), v

    @torch.no_grad()
    def encode(self, x, check=False):
        t = self.model.visual.trunk
        x = t.patch_embed(x)
        x, rope = t._pos_embed(x)
        x = t.norm_pre(x)
        for blk in t.blocks[:-1]:
            x = blk(x, rope=rope)
        blk = t.blocks[-1]
        if check:  # standard path -> should equal open_clip encode_image (token pool)
            y = t.norm(blk(x, rope=rope))
            return t.head(t.fc_norm(y[:, 0]))
        a = blk.attn
        h = blk.norm1(x)
        B, N, C = h.shape
        q, k, v = self._qkv(a, h)
        if rope is not None:
            npt = a.num_prefix_tokens
            half = getattr(a, "rotate_half", False)
            q = torch.cat([q[:, :, :npt], apply_rot_embed_cat(q[:, :, npt:], rope, half=half)], 2).type_as(v)
            k = torch.cat([k[:, :, :npt], apply_rot_embed_cat(k[:, :, npt:], rope, half=half)], 2).type_as(v)
        key = q if self.attn_mode == "qq" else k
        attn = ((q * a.scale) @ key.transpose(-2, -1)).softmax(-1)
        o = (attn @ v).transpose(1, 2).reshape(B, N, C)
        o = a.norm(o)
        o = a.proj(o)  # no residual, no FFN (ClearCLIP)
        o = t.head(t.fc_norm(t.norm(o)))
        return F.normalize(o[:, t.num_prefix_tokens:].float(), dim=-1)

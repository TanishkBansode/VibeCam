#!/usr/bin/env python3
"""Exports Apache-2.0 ByteDance-Seed Depth Anything 3 Small (DA3-SMALL) to native 16:9 CoreML MLProgram.

Key improvements over squashed 504x504 export:
  1. Native 16:9 resolution (504x280, both multiples of patch_size=14 -> 36x20 = 720 ViT tokens
     vs 36x36 = 1,296 tokens -> 1.8x fewer tokens, preserving lens aspect ratio within 1.2%).
  2. Strips unused DualDPT auxiliary ray/confidence branches (`refinenet*_aux`, `output_conv*_aux`),
     outputting only `depth` (exp) and `confidence` (exp + 1) at [1, 280, 504] FP16.
  3. Freezes bicubic `pos_embed` and 2D RoPE grids (avoids unsupported `upsample_bicubic2d` /
     `cartesian_prod` in coremltools 9.0) and avoids in-place slice assignment on `cam_token`.
"""
import argparse
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import coremltools as ct
from safetensors.torch import load_file


import shutil

def _patch_coreml_int_op():
    import coremltools.converters.mil.frontend.torch.ops as _ct_ops
    from coremltools.converters.mil.mil import Builder as mb

    def _patched_int(context, node):
        x = _ct_ops._get_inputs(context, node)[0]
        if x.val is not None:
            if isinstance(x.val, np.ndarray):
                val = int(x.val.item()) if x.val.ndim == 0 else int(x.val.flat[0])
            else:
                val = int(x.val)
            res = mb.const(val=np.int32(val), name=node.name)
        else:
            res = mb.cast(x=x, dtype="int32", name=node.name)
        context.add(res)

    _ct_ops._TORCH_OPS_REGISTRY.register_func(_patched_int, torch_alias=["int"], override=True)


def _create_uv_grid_no_meshgrid(width: int, height: int, aspect_ratio=None, dtype=None, device=None):
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    diag = (aspect_ratio ** 2 + 1.0) ** 0.5
    span_x = aspect_ratio / diag
    span_y = 1.0 / diag
    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height
    x_coords = torch.linspace(left_x, right_x, steps=width, dtype=dtype, device=device)
    y_coords = torch.linspace(top_y, bottom_y, steps=height, dtype=dtype, device=device)
    uu = x_coords.view(1, width).expand(height, width)
    vv = y_coords.view(height, 1).expand(height, width)
    return torch.stack((uu, vv), dim=-1)


class DA3SmallDepthConfWrapper(nn.Module):
    """Single-view monocular wrapper returning (depth, confidence) of shape [1, H, W]."""

    def __init__(self, backbone: nn.Module, head: nn.Module, height: int, width: int):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.height = height
        self.width = width
        self.ph = height // 14
        self.pw = width // 14

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

        # Freeze bicubic-interpolated ViT positional embedding for exact (H, W)
        # Note DA3's vision_transformer.py swaps (w, h) parameter names in interpolate_pos_encoding(x, w=H, h=W)
        dummy_toks = torch.zeros(1, 1 + self.ph * self.pw, backbone.embed_dim, dtype=torch.float32)
        with torch.no_grad():
            frozen_pos = backbone.interpolate_pos_encoding(dummy_toks, height, width)
        self.backbone.register_buffer("_frozen_pos_embed", frozen_pos)

        # Freeze 2D RoPE grids (avoids torch.cartesian_prod)
        y = torch.arange(self.ph, dtype=torch.long)
        x = torch.arange(self.pw, dtype=torch.long)
        grid = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1).reshape(-1, 2)  # (ph*pw, 2)
        pos_special = torch.zeros(1, 1, backbone.patch_start_idx, 2, dtype=torch.long)
        pos = torch.cat([pos_special, (grid + 1).view(1, 1, -1, 2)], dim=2)
        pos_nodiff = torch.cat([pos_special, torch.ones(1, 1, self.ph * self.pw, 2, dtype=torch.long)], dim=2)
        self.backbone.register_buffer("_frozen_rope_pos", pos)
        self.backbone.register_buffer("_frozen_rope_pos_nodiff", pos_nodiff)

        # Bind frozen overrides cleanly on backbone instance
        def _frozen_interp(this, x_tok, w, h):
            return this._frozen_pos_embed

        def _frozen_rope(this, B, S, H, W, device):
            return this._frozen_rope_pos.to(device), this._frozen_rope_pos_nodiff.to(device)

        def _no_inplace_interm(this, x_in, n=1, export_feat_layers=[], **kwargs):
            B, S, _, H, W = x_in.shape
            x_tok = this.prepare_tokens_with_masks(x_in)
            output = []
            aux_output = []
            total_block_len = len(this.blocks)
            blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
            p_pos, p_nodiff = this._prepare_rope(B, S, H, W, x_tok.device)

            local_x = x_tok
            for i, blk in enumerate(this.blocks):
                if i < this.rope_start or this.rope is None:
                    g_pos, l_pos = None, None
                else:
                    g_pos = p_nodiff
                    l_pos = p_pos

                if this.alt_start != -1 and i == this.alt_start:
                    # Single-view S=1: replace token 0 without in-place slice mutation
                    cam_tok = this.camera_token[:, :1].expand(B, -1, -1)
                    x_tok = torch.cat([cam_tok.unsqueeze(2), x_tok[:, :, 1:, :]], dim=2)

                if this.alt_start != -1 and i >= this.alt_start and i % 2 == 1:
                    x_tok = this.process_attention(x_tok, blk, "global", pos=g_pos)
                else:
                    x_tok = this.process_attention(x_tok, blk, "local", pos=l_pos)
                    local_x = x_tok

                if i in blocks_to_take:
                    out_x = torch.cat([local_x, x_tok], dim=-1) if this.cat_token else x_tok
                    output.append((out_x[:, :, 0], out_x))
            return output, aux_output

        self.backbone.interpolate_pos_encoding = types.MethodType(_frozen_interp, self.backbone)
        self.backbone._prepare_rope = types.MethodType(_frozen_rope, self.backbone)
        self.backbone._get_intermediate_layers_not_chunked = types.MethodType(_no_inplace_interm, self.backbone)

        # Precompute static DualDPT UV positional embeddings? Keep dynamic create_uv_grid override (constant-folded by MIL).

    def _run_depth_only_head(self, feats):
        from depth_anything_3.model.utils.head_utils import custom_interpolate

        head = self.head
        B, S, N, C = feats[0][0].shape
        flat = [f[0].reshape(B * S, N, C) for f in feats]
        resized = []
        for stage_idx, take_idx in enumerate(head.intermediate_layer_idx):
            x = flat[take_idx]  # patch_start_idx == 0 (CLS already stripped by backbone)
            x = head.norm(x)
            x = x.permute(0, 2, 1).reshape(B * S, C, self.ph, self.pw)
            x = head.projects[stage_idx](x)
            if head.pos_embed:
                x = head._add_pos_embed(x, self.width, self.height)
            x = head.resize_layers[stage_idx](x)
            resized.append(x)

        # Main depth pyramid ONLY (completely skips DualDPT aux ray/conf branches!)
        l1_rn = head.scratch.layer1_rn(resized[0])
        l2_rn = head.scratch.layer2_rn(resized[1])
        l3_rn = head.scratch.layer3_rn(resized[2])
        l4_rn = head.scratch.layer4_rn(resized[3])

        out = head.scratch.refinenet4(l4_rn, size=l3_rn.shape[2:])
        out = head.scratch.refinenet3(out, l3_rn, size=l2_rn.shape[2:])
        out = head.scratch.refinenet2(out, l2_rn, size=l1_rn.shape[2:])
        out = head.scratch.refinenet1(out, l1_rn)
        out = head.scratch.output_conv1(out)

        out = custom_interpolate(out, (self.height, self.width), mode="bilinear", align_corners=True)
        if head.pos_embed:
            out = head._add_pos_embed(out, self.width, self.height)
        main_logits = head.scratch.output_conv2(out)  # [1, 2, H, W]
        fmap = main_logits.permute(0, 2, 3, 1)
        depth = torch.exp(fmap[..., 0])               # [1, H, W]
        confidence = torch.exp(fmap[..., 1]) + 1.0    # [1, H, W]
        return depth, confidence

    def forward(self, image: torch.Tensor):
        x = (image - self.mean) / self.std
        x = x.unsqueeze(1)  # [1, 1, 3, H, W]
        feats, _ = self.backbone.get_intermediate_layers(x, n=self.backbone.out_layers)
        return self._run_depth_only_head(feats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--da3-src", required=True, help="Path to Depth-Anything-3/src")
    parser.add_argument("--weights", required=True, help="Path to model.safetensors")
    parser.add_argument("--out", required=True, help="Output .mlpackage path")
    parser.add_argument("--width", type=int, default=504)
    parser.add_argument("--height", type=int, default=280)
    parser.add_argument("--deploy-target", choices=["macos14", "macos15"], default="macos14")
    args = parser.parse_args()

    assert args.width % 14 == 0 and args.height % 14 == 0, "Width & height must be multiples of 14"

    sys.path.insert(0, os.path.abspath(args.da3_src))
    import depth_anything_3.model.utils.head_utils as head_utils
    import depth_anything_3.model.dualdpt as dualdpt_mod
    from depth_anything_3.model.dinov2.dinov2 import DinoV2
    from depth_anything_3.model.dualdpt import DualDPT

    head_utils.create_uv_grid = _create_uv_grid_no_meshgrid
    dualdpt_mod.create_uv_grid = _create_uv_grid_no_meshgrid

    print(f"[export_da3] Building DA3-Small ({args.width}x{args.height}, {args.width//14}x{args.height//14}={(args.width//14)*(args.height//14)} patch tokens)...")
    backbone_wrap = DinoV2(
        name="vits",
        out_layers=[5, 7, 9, 11],
        alt_start=4,
        qknorm_start=4,
        rope_start=4,
        cat_token=True,
    )
    head = DualDPT(dim_in=768, output_dim=2, features=64, out_channels=[48, 96, 192, 384])

    raw_state = load_file(args.weights)
    # Strip leading "model." prefix if present and partition into backbone / head
    norm_state = {}
    for k, v in raw_state.items():
        if k.startswith("model."):
            k = k[len("model."):]
        norm_state[k] = v

    bb_state = {k[len("backbone."):]: v for k, v in norm_state.items() if k.startswith("backbone.")}
    hd_state = {k[len("head."):]: v for k, v in norm_state.items() if k.startswith("head.")}
    bb_miss, bb_unexp = backbone_wrap.load_state_dict(bb_state, strict=False)
    hd_miss, hd_unexp = head.load_state_dict(hd_state, strict=False)
    hd_miss_req = [k for k in hd_miss if not k.startswith("scratch.output_conv2_aux.")]
    print(f"[export_da3] Loaded backbone ({len(bb_state)} tensors, miss={len(bb_miss)}, unexp={len(bb_unexp)}) | head ({len(hd_state)} tensors, req_miss={len(hd_miss_req)}, aux_miss={len(hd_miss)-len(hd_miss_req)}, unexp={len(hd_unexp)})")
    if bb_miss or hd_miss_req or bb_unexp or hd_unexp:
        print(f"[export_da3] ERROR state mismatch: bb_miss={bb_miss} bb_unexp={bb_unexp} hd_miss={hd_miss_req} hd_unexp={hd_unexp}", file=sys.stderr)
        sys.exit(1)

    backbone_wrap.eval()
    head.eval()
    wrapper = DA3SmallDepthConfWrapper(backbone_wrap.pretrained, head, args.height, args.width).eval()
    # Attach out_layers list expected by forward
    wrapper.backbone.out_layers = [5, 7, 9, 11]

    example = torch.rand(1, 3, args.height, args.width, dtype=torch.float32)
    with torch.no_grad():
        ref_d, ref_c = wrapper(example)
        print(f"[export_da3] PyTorch dry-run OK: depth={tuple(ref_d.shape)} [{ref_d.min():.3f}..{ref_d.max():.3f}], conf={tuple(ref_c.shape)} [{ref_c.min():.3f}..{ref_c.max():.3f}]")
        traced = torch.jit.trace(wrapper, example)

    _patch_coreml_int_op()
    target = ct.target.macOS15 if args.deploy_target == "macos15" else ct.target.macOS14
    print(f"[export_da3] Converting to CoreML MLProgram FP16 (target={args.deploy_target})...")
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, args.height, args.width),
                scale=1.0 / 255.0,
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[
            ct.TensorType(name="depth", dtype=np.float16),
            ct.TensorType(name="confidence", dtype=np.float16),
        ],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=target,
    )

    abs_out = os.path.abspath(args.out)
    tmp_out = abs_out + ".tmp"
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    if os.path.exists(tmp_out):
        shutil.rmtree(tmp_out)
    mlmodel.save(tmp_out)
    if os.path.exists(abs_out):
        shutil.rmtree(abs_out)
    os.rename(tmp_out, abs_out)
    print(f"[export_da3] Saved -> {args.out}")

    # Mandatory numerical parity & finiteness check on uint8 RGB scene
    from PIL import Image
    rng = np.random.default_rng(7)
    img_u8 = rng.integers(0, 256, size=(args.height, args.width, 3), dtype=np.uint8)
    with torch.no_grad():
        pt_d, pt_c = wrapper(torch.from_numpy(img_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0))
        pt_d, pt_c = pt_d.numpy(), pt_c.numpy()
    cm_preds = mlmodel.predict({"image": Image.fromarray(img_u8, mode="RGB")})
    cm_d = cm_preds["depth"].astype(np.float32)
    cm_c = cm_preds["confidence"].astype(np.float32)
    if not (np.isfinite(cm_d).all() and np.isfinite(cm_c).all()):
        print("[export_da3] ERROR: CoreML depth/confidence contains non-finite values!", file=sys.stderr)
        sys.exit(1)
    d_diff = np.abs(pt_d - cm_d).max()
    c_diff = np.abs(pt_c - cm_c).max()
    d_corr = float(np.corrcoef(pt_d.ravel(), cm_d.ravel())[0, 1])
    c_corr = float(np.corrcoef(pt_c.ravel(), cm_c.ravel())[0, 1])
    print(f"[export_da3] Parity check: depth max_abs={d_diff:.5f} corr={d_corr:.6f} | conf max_abs={c_diff:.5f} corr={c_corr:.6f}")
    if d_corr < 0.999 or c_corr < 0.999:
        print("[export_da3] ERROR: CoreML parity correlation dropped below 0.999!", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

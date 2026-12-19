#!/usr/bin/env python3
"""Exports MIT BiSeNet 19-class FaceParsing (79999_iter.pth) to CoreML MLProgram FP16.

Key improvements over legacy Espresso argmax_out export:
  1. Drops unused auxiliary training heads (conv_out16, conv_out32).
  2. Strips trailing `8x` bilinear upsample and ANE-breaking `topk` (argmax).
  3. Outputs raw `[1, 19, 64, 64]` FP16 logits (155 KB vs 1 MB argmax / 10-20 MB 512x512 logits).
  4. Metal (`FaceParsePrep.metal`) performs exact `align_corners=True` bilinear upsample + softmax
     in ~0.1 ms, giving flicker-free soft probabilities across hair, eyes, brows, lips, and glasses.

Architecture mirrors `zllrunning/face-parsing.PyTorch` (MIT License, Copyright 2019 zll).
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct

EXPECTED_SHA256 = "468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567"


class ConvBNReLU(nn.Module):
    def __init__(self, in_chan: int, out_chan: int, ks: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=ks, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_chan)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class BasicBlock(nn.Module):
    def __init__(self, in_chan: int, out_chan: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_chan)
        self.conv2 = nn.Conv2d(out_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_chan)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if in_chan != out_chan or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_chan, out_chan, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_chan),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(residual))
        shortcut = self.downsample(x) if self.downsample is not None else x
        return self.relu(shortcut + residual)


def _make_layer(in_chan: int, out_chan: int, bnum: int, stride: int = 1) -> nn.Sequential:
    layers = [BasicBlock(in_chan, out_chan, stride=stride)]
    for _ in range(bnum - 1):
        layers.append(BasicBlock(out_chan, out_chan, stride=1))
    return nn.Sequential(*layers)


class Resnet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = _make_layer(64, 64, bnum=2, stride=1)
        self.layer2 = _make_layer(64, 128, bnum=2, stride=2)
        self.layer3 = _make_layer(128, 256, bnum=2, stride=2)
        self.layer4 = _make_layer(256, 512, bnum=2, stride=2)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.maxpool(x)
        x = self.layer1(x)
        feat8 = self.layer2(x)
        feat16 = self.layer3(feat8)
        feat32 = self.layer4(feat16)
        return feat8, feat16, feat32


class AttentionRefinementModule(nn.Module):
    def __init__(self, in_chan: int, out_chan: int):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, out_chan, ks=3, stride=1, padding=1)
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
        self.bn_atten = nn.BatchNorm2d(out_chan)
        self.sigmoid_atten = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)
        atten = F.adaptive_avg_pool2d(feat, 1)
        atten = self.sigmoid_atten(self.bn_atten(self.conv_atten(atten)))
        return feat * atten


class ContextPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = Resnet18()
        self.arm16 = AttentionRefinementModule(256, 128)
        self.arm32 = AttentionRefinementModule(512, 128)
        self.conv_head32 = ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
        self.conv_head16 = ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
        self.conv_avg = ConvBNReLU(512, 128, ks=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor):
        feat8, feat16, feat32 = self.resnet(x)
        h8, w8 = feat8.shape[2], feat8.shape[3]
        h16, w16 = feat16.shape[2], feat16.shape[3]
        h32, w32 = feat32.shape[2], feat32.shape[3]

        avg = self.conv_avg(F.adaptive_avg_pool2d(feat32, 1))
        avg_up = F.interpolate(avg, (h32, w32), mode="nearest")

        feat32_arm = self.arm32(feat32)
        feat32_up = self.conv_head32(F.interpolate(feat32_arm + avg_up, (h16, w16), mode="nearest"))

        feat16_arm = self.arm16(feat16)
        feat16_up = self.conv_head16(F.interpolate(feat16_arm + feat32_up, (h8, w8), mode="nearest"))
        return feat8, feat16_up


class FeatureFusionModule(nn.Module):
    def __init__(self, in_chan: int, out_chan: int):
        super().__init__()
        self.convblk = ConvBNReLU(in_chan, out_chan, ks=1, stride=1, padding=0)
        self.conv1 = nn.Conv2d(out_chan, out_chan // 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(out_chan // 4, out_chan, kernel_size=1, stride=1, padding=0, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, fsp: torch.Tensor, fcp: torch.Tensor) -> torch.Tensor:
        feat = self.convblk(torch.cat([fsp, fcp], dim=1))
        atten = self.sigmoid(self.conv2(self.relu(self.conv1(F.adaptive_avg_pool2d(feat, 1)))))
        return feat * atten + feat


class BiSeNetOutput(nn.Module):
    def __init__(self, in_chan: int, mid_chan: int, n_classes: int):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, mid_chan, ks=3, stride=1, padding=1)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(self.conv(x))


class BiSeNetInference64(nn.Module):
    """Inference-only BiSeNet returning raw [1, 19, 64, 64] logits (no aux heads, no topk, no 8x upsample)."""

    def __init__(self, n_classes: int = 19):
        super().__init__()
        self.cp = ContextPath()
        self.ffm = FeatureFusionModule(256, 256)
        self.conv_out = BiSeNetOutput(256, 256, n_classes)

        # Register ImageNet normalization constants inside graph
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        feat_res8, feat_cp8 = self.cp(x)
        feat_fuse = self.ffm(feat_res8, feat_cp8)
        return self.conv_out(feat_fuse)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


import shutil

def save_mlpackage_atomic(mlmodel, out_path: str):
    abs_out = os.path.abspath(out_path)
    tmp_out = abs_out + ".tmp"
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    if os.path.exists(tmp_out):
        shutil.rmtree(tmp_out)
    mlmodel.save(tmp_out)
    if os.path.exists(abs_out):
        shutil.rmtree(abs_out)
    os.rename(tmp_out, abs_out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pth_path")
    parser.add_argument("out_mlpackage")
    parser.add_argument("--skip-sha-check", action="store_true")
    parser.add_argument("--deploy-target", choices=["macos14", "macos15"], default="macos14")
    args = parser.parse_args()

    if not args.skip_sha_check:
        digest = sha256_file(args.pth_path)
        if digest != EXPECTED_SHA256:
            print(f"[export_faceparsing] ERROR: SHA-256 mismatch!\n  got:      {digest}\n  expected: {EXPECTED_SHA256}", file=sys.stderr)
            sys.exit(1)
        print(f"[export_faceparsing] Verified SHA-256: {digest[:16]}...")

    state = torch.load(args.pth_path, map_location="cpu", weights_only=True)
    # Drop unused auxiliary heads (conv_out16, conv_out32) cleanly
    filtered = {k: v for k, v in state.items() if not k.startswith(("conv_out16.", "conv_out32."))}
    dropped = len(state) - len(filtered)
    print(f"[export_faceparsing] Loaded checkpoint: keeping {len(filtered)} tensors, dropped {dropped} aux-head tensors.")

    model = BiSeNetInference64(n_classes=19)
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    # Only the two normalization buffers may be missing from the checkpoint
    unexpected_missing = [k for k in missing if k not in {"mean", "std"}]
    if unexpected_missing or unexpected:
        print(f"[export_faceparsing] ERROR: state_dict mismatch!\n  missing: {unexpected_missing}\n  unexpected: {unexpected}", file=sys.stderr)
        sys.exit(1)
    model.eval()

    example = torch.rand(1, 3, 512, 512, dtype=torch.float32)
    with torch.no_grad():
        ref_out = model(example).numpy()
        assert ref_out.shape == (1, 19, 64, 64), f"Unexpected output shape: {ref_out.shape}"
        traced = torch.jit.trace(model, example)

    target = ct.target.macOS15 if args.deploy_target == "macos15" else ct.target.macOS14
    print(f"[export_faceparsing] Converting to CoreML MLProgram FP16 ([1, 19, 64, 64] logits, target={args.deploy_target})...")
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, 512, 512),
                scale=1.0 / 255.0,
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[
            ct.TensorType(name="logits", dtype=np.float16)
        ],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=target,
    )

    save_mlpackage_atomic(mlmodel, args.out_mlpackage)
    print(f"[export_faceparsing] Saved -> {args.out_mlpackage}")

    # Mandatory numerical parity check: CoreML output vs PyTorch FP32 reference on uint8 RGB input
    from PIL import Image
    rng = np.random.default_rng(42)
    img_u8 = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(img_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)).numpy()
    pil_img = Image.fromarray(img_u8, mode="RGB")
    cm_out = mlmodel.predict({"image": pil_img})["logits"].astype(np.float32)
    if not np.isfinite(cm_out).all():
        print("[export_faceparsing] ERROR: CoreML output contains non-finite values!", file=sys.stderr)
        sys.exit(1)
    diff = np.abs(pt_logits - cm_out)
    match = (pt_logits.argmax(axis=1) == cm_out.argmax(axis=1)).mean() * 100.0
    print(f"[export_faceparsing] Parity check: max_abs={diff.max():.4f}, mean_abs={diff.mean():.5f}, argmax_match={match:.2f}%")
    if diff.max() > 0.25 or match < 98.0:
        print("[export_faceparsing] ERROR: CoreML parity exceeded tolerance!", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Converts MIT Informative Drawings (sk_model.pth, CVPR 2022) to native 16:9 CoreML MLProgram."""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import coremltools as ct


class ResidualBlock(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class Generator(nn.Module):
    def __init__(self, input_nc: int = 3, output_nc: int = 1, n_residual_blocks: int = 3):
        super().__init__()
        self.model0 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        )
        model1 = []
        in_features = 64
        out_features = in_features * 2
        for _ in range(2):
            model1 += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features * 2
        self.model1 = nn.Sequential(*model1)

        self.model2 = nn.Sequential(*[ResidualBlock(in_features) for _ in range(n_residual_blocks)])

        model3 = []
        out_features = in_features // 2
        for _ in range(2):
            model3 += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features // 2
        self.model3 = nn.Sequential(*model3)

        self.model4 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_nc, 7),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.model0(x)
        x = self.model1(x)
        x = self.model2(x)
        x = self.model3(x)
        x = self.model4(x)
        return torch.sigmoid(x)


class NormalizedLineArtWrapper(nn.Module):
    """Guarantees output shape [1, H, W] with polarity: 0.0 = clean white paper, 1.0 = black artist ink."""
    def __init__(self, base: nn.Module, invert: bool):
        super().__init__()
        self.base = base
        self.invert = invert

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        out = self.base(image)
        if self.invert:
            out = 1.0 - out
        return out.squeeze(1)


def main():
    if len(sys.argv) < 3:
        print("Usage: export_lineart.py <sk_model.pth> <out.mlpackage>")
        sys.exit(1)

    pth_path = sys.argv[1]
    out_path = sys.argv[2]

    # Exact 16:9 widescreen divisible by 4 -> matches 1280x720 camera with zero aspect squash!
    H, W = 288, 512

    print(f"[export_lineart] Loading PyTorch checkpoint: {pth_path}")
    state = torch.load(pth_path, map_location="cpu", weights_only=True)
    # Count residual blocks dynamically in case a 9-block variant is ever passed
    res_indices = {int(k.split(".")[1]) for k in state.keys() if k.startswith("model2.")}
    n_res = (max(res_indices) + 1) if res_indices else 3
    print(f"[export_lineart] Detected n_residual_blocks = {n_res}")

    gen = Generator(3, 1, n_residual_blocks=n_res)
    gen.load_state_dict(state, strict=True)
    gen.eval()

    # Automatic polarity self-test using a clean black square on a white canvas
    with torch.no_grad():
        test_img = torch.ones(1, 3, H, W, dtype=torch.float32)
        test_img[:, :, 80:208, 160:352] = 0.0
        raw_out = gen(test_img)
        bg_mean = float(raw_out[0, 0, 10:40, 10:40].mean())
        edge_val = float(raw_out[0, 0, 78:83, 200:300].min() if bg_mean > 0.5 else raw_out[0, 0, 78:83, 200:300].max())
        invert = bg_mean > 0.5
        print(f"[export_lineart] Polarity check -> raw bg_mean={bg_mean:.3f}, edge={edge_val:.3f} -> invert={invert} (output 1.0 = ink)")

    wrapper = NormalizedLineArtWrapper(gen, invert=invert).eval()
    example = torch.rand(1, 3, H, W, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example)

    print(f"[export_lineart] Converting to CoreML MLProgram FP16 ({W}x{H})...")
    precision = ct.transform.FP16ComputePrecision(
        op_selector=lambda op: op.op_type not in {"instance_norm", "reduce_mean", "reduce_sum"}
    )
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, H, W),
                scale=1.0 / 255.0,
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[
            ct.TensorType(name="lineart", dtype=np.float16)
        ],
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.macOS14,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    mlmodel.save(out_path)
    print(f"[export_lineart] Saved CoreML package -> {out_path}")


if __name__ == "__main__":
    main()

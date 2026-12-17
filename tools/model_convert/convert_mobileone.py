"""Convert MIT-licensed MobileOne-S0 gaze model (yakhyo/gaze-estimation) to CoreML.

Outputs:
  - gaze_summary: [yaw_deg, pitch_deg, yaw_std_deg, pitch_std_deg]
  - gaze_embedding: 16-D projection of penultimate features onto the top singular
    directions of [fc_yaw.weight; fc_pitch.weight] for few-shot personal calibration.
"""

from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct

from mobileone import mobileone_s0, reparameterize_model


class SightlineGazeNet(nn.Module):
    def __init__(self, backbone: nn.Module, proj_matrix: torch.Tensor):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # Gaze360 binning: 90 bins of width 4 deg, offset -180 deg.
        # Compute moments in normalized [0, 1] range so FP16 stays well-conditioned.
        u = torch.arange(90, dtype=torch.float32) / 90.0
        self.register_buffer("bin_u", u.view(1, 90))
        # [1024, 12] orthonormal gaze subspace basis
        self.register_buffer("proj_matrix", proj_matrix)

    def forward(self, x: torch.Tensor):
        # Input x is RGB in [0, 1], shape [1, 3, 448, 448]
        x = (x - self.mean) / self.std
        x = self.backbone.stage0(x)
        x = self.backbone.stage1(x)
        x = self.backbone.stage2(x)
        x = self.backbone.stage3(x)
        x = self.backbone.stage4(x)
        x = self.backbone.gap(x)
        feat = x.view(x.size(0), -1)

        yaw_logits = self.backbone.fc_yaw(feat)
        pitch_logits = self.backbone.fc_pitch(feat)

        yaw_prob = F.softmax(yaw_logits, dim=1)
        pitch_prob = F.softmax(pitch_logits, dim=1)

        yaw_u = torch.sum(yaw_prob * self.bin_u, dim=1, keepdim=True)
        pitch_u = torch.sum(pitch_prob * self.bin_u, dim=1, keepdim=True)

        yaw_var_u = torch.sum(yaw_prob * (self.bin_u - yaw_u) ** 2, dim=1, keepdim=True)
        pitch_var_u = torch.sum(pitch_prob * (self.bin_u - pitch_u) ** 2, dim=1, keepdim=True)

        yaw_deg = yaw_u * 360.0 - 180.0
        pitch_deg = pitch_u * 360.0 - 180.0
        yaw_std = torch.sqrt(yaw_var_u + 1e-6) * 360.0
        pitch_std = torch.sqrt(pitch_var_u + 1e-6) * 360.0

        gaze_summary = torch.cat([yaw_deg, pitch_deg, yaw_std, pitch_std], dim=1)
        # L2-normalized feature projection into top-12 gaze-sensitive directions
        feat_norm = feat / (torch.norm(feat, dim=1, keepdim=True) + 1e-6)
        gaze_embedding = torch.matmul(feat_norm, self.proj_matrix)
        return gaze_summary, gaze_embedding


def load_backbone(weights_path: Path) -> nn.Module:
    sd = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    is_fused = any("reparam_conv" in k for k in sd.keys())
    print(f"Loaded checkpoint ({len(sd)} tensors), fused={is_fused}")
    model = mobileone_s0(pretrained=False, num_classes=90, inference_mode=is_fused)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    print(f"Loaded strict=True (missing={len(missing)}, unexpected={len(unexpected)})")
    model.eval()
    if not is_fused:
        model = reparameterize_model(model)
        model.eval()
        print("Reparameterized MobileOne-S0 to single-branch inference mode")
    return model


def main():
    root = Path(__file__).resolve().parent
    weights_path = root / "mobileone_s0.pt"
    out_pkg = root.parent.parent / "Resources" / "SightlineGaze.mlpackage"
    out_pkg.parent.mkdir(parents=True, exist_ok=True)

    backbone = load_backbone(weights_path)

    # Extract top-12 right singular vectors of [fc_yaw.weight; fc_pitch.weight]
    W = torch.cat([backbone.fc_yaw.weight.detach(), backbone.fc_pitch.weight.detach()], dim=0)
    _, S, Vh = torch.linalg.svd(W, full_matrices=False)
    proj = Vh[:12, :].T.contiguous()  # [1024, 12]
    explained = float((S[:12] ** 2).sum() / (S ** 2).sum())
    print(f"Top-12 gaze subspace captures {explained * 100:.1f}% of readout energy")

    wrapper = SightlineGazeNet(backbone, proj).eval()

    example = torch.rand(1, 3, 448, 448)
    with torch.no_grad():
        ref_summary, ref_embed = wrapper(example)
        traced = torch.jit.trace(wrapper, example)
        tr_summary, tr_embed = traced(example)
        assert torch.allclose(ref_summary, tr_summary, atol=1e-5)
        assert torch.allclose(ref_embed, tr_embed, atol=1e-5)

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        inputs=[
            ct.ImageType(
                name="face_image",
                shape=(1, 3, 448, 448),
                scale=1.0 / 255.0,
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[
            ct.TensorType(name="gaze_summary"),
            ct.TensorType(name="gaze_embedding"),
        ],
    )
    mlmodel.author = "Sightline (MobileOne-S0 gaze backbone, MIT license)"
    mlmodel.short_description = (
        "Appearance-based 3D gaze estimation (yaw, pitch, epistemic std, and 16-D gaze subspace embedding)"
    )
    mlmodel.save(str(out_pkg))
    print(f"Saved CoreML package to {out_pkg}")

    # Verify numerical parity and benchmark CoreML inference on this Mac
    from PIL import Image

    img_arr = (example[0].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img_arr, mode="RGB")
    # Recompute exact reference on quantized uint8 image
    exact_x = torch.from_numpy(img_arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        exact_summary, exact_embed = wrapper(exact_x)

    loaded = ct.models.MLModel(str(out_pkg))
    # Warmup
    for _ in range(5):
        out = loaded.predict({"face_image": pil_img})
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        out = loaded.predict({"face_image": pil_img})
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters

    cm_summary = np.array(out["gaze_summary"]).reshape(-1)
    cm_embed = np.array(out["gaze_embedding"]).reshape(-1)
    pt_summary = exact_summary.numpy().reshape(-1)
    pt_embed = exact_embed.numpy().reshape(-1)
    max_diff_summary = float(np.max(np.abs(cm_summary - pt_summary)))
    max_diff_embed = float(np.max(np.abs(cm_embed - pt_embed)))
    print(f"PyTorch summary: {pt_summary.round(4)}")
    print(f"CoreML  summary: {cm_summary.round(4)}")
    print(f"Max diff summary={max_diff_summary:.4f} deg, embed={max_diff_embed:.4f}")
    print(f"CoreML avg latency ({iters} runs): {dt_ms:.2f} ms")


if __name__ == "__main__":
    main()

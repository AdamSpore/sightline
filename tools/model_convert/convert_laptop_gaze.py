"""Convert MIT-licensed laptop-domain gaze models (hysts/ptgaze) to CoreML FP16:

1. Resources/SightlineLaptopGaze.mlmodelc  (MPIIFaceGaze resnet_simple, ~4.83 deg MAE on laptops)
   - Input:  face_image  [1, 3, 224, 224] RGB ImageType (internal RGB->BGR + exact ImageNet BGR norm)
   - Output: gaze_angles [1, 2]  -> [yaw_deg, pitch_deg]
             gaze_embed  [1, 6]  -> normalized 6-D attention-weighted gaze subspace embedding

2. Resources/SightlineEyeGaze.mlmodelc     (MPIIGaze resnet_preact, ~5.73 deg MAE binocular eye-crop)
   - Input:  eye_images  [2, 1, 36, 60] grayscale float32 in [0, 1] (index 0 = right eye mirrored, index 1 = left eye)
             head_poses  [2, 2]         float32 [pitch_rad, yaw_rad] (index 0 yaw already mirrored or handled)
   - Output: eye_gaze    [2, 2]  -> per-eye [yaw_deg, pitch_deg]
             eye_embed   [1, 6]  -> binocular averaged 6-D gaze-subspace embedding
"""

from pathlib import Path
import subprocess
import time
import urllib.request

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from safetensors.torch import load_file


# ---------------------------------------------------------------------------
# 1. MPIIFaceGaze resnet_simple (truncated ResNet-18 + spatial-weights head)
# ---------------------------------------------------------------------------

class ResNetSimpleBackbone(torchvision.models.ResNet):
    def __init__(self) -> None:
        super().__init__(torchvision.models.resnet.BasicBlock, [2, 2, 2, 1])
        del self.layer4
        del self.avgpool
        del self.fc
        self.n_features = 256

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)


class MPIIFaceGazeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.feature_extractor = ResNetSimpleBackbone()
        n_channels = self.feature_extractor.n_features
        self.conv = nn.Conv2d(n_channels, 1, kernel_size=1, stride=1, padding=0)
        self.fc = nn.Linear(n_channels * 14 * 14, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(x)
        y = F.relu(self.conv(x))
        x = x * y
        x = x.view(x.size(0), -1)
        return self.fc(x)


class SightlineLaptopGazeWrapper(nn.Module):
    """Wraps MPIIFaceGaze resnet_simple with RGB->BGR conversion, exact BGR ImageNet norm,
    and built-in batch=2 Horizontal-Flip Test-Time Augmentation (TTA):
    runs [orig, flip] in ONE Apple Neural Engine call and fuses equivariantly:
      yaw   = 0.5 * (yaw_orig - yaw_flip)
      pitch = 0.5 * (pitch_orig + pitch_flip)
    Returns:
      gaze_angles [1, 2] -> [yaw_deg, pitch_deg]
      gaze_embed  [1, 6] -> symmetric averaged 6-D spatial-attention embedding
      flip_diff   [1, 2] -> [|yaw_orig + yaw_flip|, |pitch_orig - pitch_flip|] (epistemic uncertainty)"""

    def __init__(self, core: MPIIFaceGazeModel, proj: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        # Exact ptgaze MPIIFaceGaze BGR mean/std (applied after flipping RGB -> BGR)
        self.register_buffer("bgr_mean", torch.tensor([0.406, 0.456, 0.485]).view(1, 3, 1, 1))
        self.register_buffer("bgr_std", torch.tensor([0.225, 0.224, 0.229]).view(1, 3, 1, 1))
        self.register_buffer("proj", proj)  # [256, 6]
        self.rad2deg = 180.0 / float(np.pi)

    def forward(self, rgb01: torch.Tensor):
        # Convert RGB [1, 3, 224, 224] in [0, 1] -> BGR normalized, then stack [orig, hflip] -> [2, 3, 224, 224]
        r = rgb01[:, 0:1, :, :]
        g = rgb01[:, 1:2, :, :]
        b = rgb01[:, 2:3, :, :]
        bgr = torch.cat([b, g, r], dim=1)
        x_orig = (bgr - self.bgr_mean) / self.bgr_std
        x_flip = torch.flip(x_orig, dims=[3])
        x = torch.cat([x_orig, x_flip], dim=0)       # [2, 3, 224, 224]

        fmap = self.core.feature_extractor(x)        # [2, 256, 14, 14]
        attn = F.relu(self.core.conv(fmap))          # [2, 1, 14, 14]
        weighted = fmap * attn                       # [2, 256, 14, 14]
        flat = weighted.reshape(2, 256 * 14 * 14)    # [2, 50176]
        pred_rad = self.core.fc(flat)                # [2, 2] = [pitch_rad, yaw_rad]

        pitch_orig = pred_rad[0:1, 0:1] * self.rad2deg
        yaw_orig = pred_rad[0:1, 1:2] * self.rad2deg
        pitch_flip = pred_rad[1:2, 0:1] * self.rad2deg
        yaw_flip = pred_rad[1:2, 1:2] * self.rad2deg

        # Equivariant Horizontal-Flip TTA fusion (+yaw = looking right; flipping negates yaw, preserves pitch)
        yaw_deg = 0.5 * (yaw_orig - yaw_flip)
        pitch_deg = 0.5 * (pitch_orig + pitch_flip)
        gaze_angles = torch.cat([yaw_deg, pitch_deg], dim=1)

        # Symmetry disagreement serves as a live epistemic uncertainty indicator
        flip_diff_yaw = torch.abs(yaw_orig + yaw_flip)
        flip_diff_pitch = torch.abs(pitch_orig - pitch_flip)
        flip_diff = torch.cat([flip_diff_yaw, flip_diff_pitch], dim=1)

        pooled = torch.mean(weighted, dim=(2, 3))    # [2, 256]
        pooled_mean = torch.mean(pooled, dim=0, keepdim=True)  # [1, 256]
        pooled_norm = pooled_mean / (torch.norm(pooled_mean, dim=1, keepdim=True) + 1e-6)
        gaze_embed = torch.matmul(pooled_norm, self.proj)  # [1, 6]
        return gaze_angles, gaze_embed, flip_diff


# ---------------------------------------------------------------------------
# 2. MPIIGaze resnet_preact (dedicated 36x60 binocular eye-crop network)
# ---------------------------------------------------------------------------

class PreActBasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut.add_module(
                "conv", nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(x), inplace=False)
        y = self.conv1(x)
        y = F.relu(self.bn2(y), inplace=False)
        y = self.conv2(y)
        return y + self.shortcut(x)


class MPIIGazeEyeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c = [16, 32, 64]
        self.conv = nn.Conv2d(1, c[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.stage1 = nn.Sequential()
        self.stage1.add_module("block1", PreActBasicBlock(c[0], c[0], stride=1))
        self.stage2 = nn.Sequential()
        self.stage2.add_module("block1", PreActBasicBlock(c[0], c[1], stride=2))
        self.stage3 = nn.Sequential()
        self.stage3.add_module("block1", PreActBasicBlock(c[1], c[2], stride=2))
        self.bn = nn.BatchNorm2d(c[2])
        self.fc = nn.Linear(64 + 2, 2)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = F.relu(self.bn(x), inplace=False)
        x = F.adaptive_avg_pool2d(x, output_size=1)
        return x.reshape(2, 64)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.fc(torch.cat([feat, y], dim=1))


class SightlineEyeGazeWrapper(nn.Module):
    """Batched binocular 36x60 eye-crop wrapper returning [2, 2] [yaw_deg, pitch_deg] + [1, 6] embedding."""

    def __init__(self, core: MPIIGazeEyeModel, proj: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        self.register_buffer("proj", proj)  # [64, 6]
        self.rad2deg = 180.0 / float(np.pi)

    def forward(self, eye_images: torch.Tensor, head_poses: torch.Tensor):
        # eye_images: [2, 1, 36, 60] in [0, 1]
        # head_poses: [2, 2] = [pitch_rad, yaw_rad]
        feat = self.core.forward_features(eye_images)           # [2, 64]
        pred_rad = self.core.fc(torch.cat([feat, head_poses], dim=1))  # [2, 2] = [pitch, yaw]
        pitch_deg = pred_rad[:, 0:1] * self.rad2deg
        yaw_deg = pred_rad[:, 1:2] * self.rad2deg
        eye_gaze = torch.cat([yaw_deg, pitch_deg], dim=1)       # [2, 2]

        mean_feat = torch.mean(feat, dim=0, keepdim=True)       # [1, 64]
        mean_norm = mean_feat / (torch.norm(mean_feat, dim=1, keepdim=True) + 1e-6)
        eye_embed = torch.matmul(mean_norm, self.proj)          # [1, 6]
        return eye_gaze, eye_embed


def download_if_missing(url: str, dst: Path) -> Path:
    if not dst.exists() or dst.stat().st_size < 10_000:
        print(f"Downloading {url} -> {dst.name}...")
        urllib.request.urlretrieve(url, dst)
    print(f"Ready: {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
    return dst


def compile_mlpackage(mlpkg: Path, out_dir: Path) -> Path:
    cmd = ["xcrun", "coremlcompiler", "compile", str(mlpkg), str(out_dir)]
    subprocess.run(cmd, check=True)
    compiled = out_dir / (mlpkg.stem + ".mlmodelc")
    print(f"Compiled -> {compiled}")
    return compiled


def convert_mpiifacegaze(cache_dir: Path, resources_dir: Path) -> None:
    ckpt = download_if_missing(
        "https://huggingface.co/hysts/ptgaze-mpiifacegaze-resnet-simple/resolve/main/model.safetensors",
        cache_dir / "mpiifacegaze_resnet_simple.safetensors",
    )
    core = MPIIFaceGazeModel()
    sd = load_file(str(ckpt))
    missing, unexpected = core.load_state_dict(sd, strict=True)
    print(f"[MPIIFaceGaze] Loaded strict=True (missing={len(missing)}, unexpected={len(unexpected)})")
    core.eval()

    # Build a clean 6-D readout subspace from fc.weight reshaped as [2, 256, 196] -> [392, 256]
    W = core.fc.weight.detach().view(2, 256, 196).permute(0, 2, 1).reshape(-1, 256)
    _, _, Vh = torch.linalg.svd(W, full_matrices=False)
    proj = Vh[:6, :].T.contiguous()  # [256, 6]

    wrapper = SightlineLaptopGazeWrapper(core, proj).eval()
    example = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        ref_angles, ref_embed, ref_diff = wrapper(example)
        traced = torch.jit.trace(wrapper, example)
        tr_angles, tr_embed, tr_diff = traced(example)
        assert torch.allclose(ref_angles, tr_angles, atol=1e-5)
        assert torch.allclose(ref_embed, tr_embed, atol=1e-5)
        assert torch.allclose(ref_diff, tr_diff, atol=1e-5)

    mlpkg = resources_dir / "SightlineLaptopGaze.mlpackage"
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        inputs=[
            ct.ImageType(
                name="face_image",
                shape=(1, 3, 224, 224),
                scale=1.0 / 255.0,
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[
            ct.TensorType(name="gaze_angles"),
            ct.TensorType(name="gaze_embed"),
            ct.TensorType(name="flip_diff"),
        ],
    )
    mlmodel.author = "Sightline (MPIIFaceGaze resnet_simple + Horizontal-Flip TTA, MIT weights via hysts/ptgaze)"
    mlmodel.short_description = "Close-range laptop full-face 3D gaze estimator with built-in batch=2 Flip-TTA + 6-D embedding"
    mlmodel.save(str(mlpkg))

    # Numerical parity & CoreML benchmark
    from PIL import Image
    arr = (example[0].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    exact_x = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        pt_ang, pt_emb, pt_diff = wrapper(exact_x)

    loaded = ct.models.MLModel(str(mlpkg))
    for _ in range(5):
        out = loaded.predict({"face_image": pil})
    t0 = time.perf_counter()
    for _ in range(30):
        out = loaded.predict({"face_image": pil})
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    diff_ang = float(np.max(np.abs(np.array(out["gaze_angles"]).reshape(-1) - pt_ang.numpy().reshape(-1))))
    diff_emb = float(np.max(np.abs(np.array(out["gaze_embed"]).reshape(-1) - pt_emb.numpy().reshape(-1))))
    diff_flp = float(np.max(np.abs(np.array(out["flip_diff"]).reshape(-1) - pt_diff.numpy().reshape(-1))))
    print(f"[MPIIFaceGaze+FlipTTA] Parity max diff: angles={diff_ang:.4f} deg, embed={diff_emb:.4f}, flip_diff={diff_flp:.4f}, avg latency={dt_ms:.2f} ms")
    compile_mlpackage(mlpkg, resources_dir)


def convert_mpiigaze_eye(cache_dir: Path, resources_dir: Path) -> None:
    ckpt = download_if_missing(
        "https://huggingface.co/hysts/ptgaze-mpiigaze-resnet-preact/resolve/main/model.safetensors",
        cache_dir / "mpiigaze_resnet_preact.safetensors",
    )
    core = MPIIGazeEyeModel()
    sd = load_file(str(ckpt))
    missing, unexpected = core.load_state_dict(sd, strict=True)
    print(f"[MPIIGaze-Eye] Loaded strict=True (missing={len(missing)}, unexpected={len(unexpected)})")
    core.eval()

    # Readout subspace on the 64-D eye visual features (first 64 columns of fc.weight [2, 66])
    # Plus top orthogonal directions from last conv weights so we get a rich 6-D basis.
    W_fc = core.fc.weight.detach()[:, :64]  # [2, 64]
    W_conv = core.stage3.block1.conv2.weight.detach().reshape(64, -1).T  # [576, 64]
    W_comb = torch.cat([W_fc * 10.0, W_conv / (W_conv.norm() + 1e-6)], dim=0)
    _, _, Vh = torch.linalg.svd(W_comb, full_matrices=False)
    proj = Vh[:6, :].T.contiguous()  # [64, 6]

    wrapper = SightlineEyeGazeWrapper(core, proj).eval()
    ex_img = torch.rand(2, 1, 36, 60)
    ex_pose = torch.zeros(2, 2)
    with torch.no_grad():
        ref_ang, ref_emb = wrapper(ex_img, ex_pose)
        traced = torch.jit.trace(wrapper, (ex_img, ex_pose))
        tr_ang, tr_emb = traced(ex_img, ex_pose)
        assert torch.allclose(ref_ang, tr_ang, atol=1e-5)
        assert torch.allclose(ref_emb, tr_emb, atol=1e-5)

    mlpkg = resources_dir / "SightlineEyeGaze.mlpackage"
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        inputs=[
            ct.TensorType(name="eye_images", shape=(2, 1, 36, 60), dtype=np.float32),
            ct.TensorType(name="head_poses", shape=(2, 2), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="eye_gaze"),
            ct.TensorType(name="eye_embed"),
        ],
    )
    mlmodel.author = "Sightline (MPIIGaze resnet_preact binocular eye-crop, MIT weights via hysts/ptgaze)"
    mlmodel.short_description = "Batched 36x60 binocular grayscale eye-crop gaze estimator + 6-D eye embedding"
    mlmodel.save(str(mlpkg))

    loaded = ct.models.MLModel(str(mlpkg))
    in_dict = {"eye_images": ex_img.numpy(), "head_poses": ex_pose.numpy()}
    for _ in range(5):
        out = loaded.predict(in_dict)
    t0 = time.perf_counter()
    for _ in range(30):
        out = loaded.predict(in_dict)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    diff_ang = float(np.max(np.abs(np.array(out["eye_gaze"]).reshape(-1) - ref_ang.numpy().reshape(-1))))
    diff_emb = float(np.max(np.abs(np.array(out["eye_embed"]).reshape(-1) - ref_emb.numpy().reshape(-1))))
    print(f"[MPIIGaze-Eye] Parity max diff: angles={diff_ang:.4f} deg, embed={diff_emb:.4f}, avg latency={dt_ms:.2f} ms")
    compile_mlpackage(mlpkg, resources_dir)


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    resources_dir = root / "Resources"
    resources_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("/tmp/sightline_model_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    convert_mpiifacegaze(cache_dir, resources_dir)
    convert_mpiigaze_eye(cache_dir, resources_dir)
    print("✅ Both laptop-domain CoreML gaze models converted and compiled!")


if __name__ == "__main__":
    main()

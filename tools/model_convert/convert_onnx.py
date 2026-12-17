"""Convert Sightline's 3-model neural gaze ensemble to cross-platform ONNX (Windows DirectML / CPU / Linux):

1. SightlineGazeTR.onnx      (GazeTR-Hybrid ResNet-18 + 6-layer Transformer, ETH-XGaze pretrained, built-in Flip-TTA)
   - Input:  face_image  float32 [1, 3, 224, 224] RGB in [0, 1]
   - Output: gaze_angles float32 [1, 2] -> canonical [yaw_deg, pitch_deg] (+yaw = user looking RIGHT, +pitch = UP)
             cls_embed   float32 [1, 8] -> top-8 SVD readout of 32-D Transformer CLS token
             flip_diff   float32 [1, 2] -> [|yaw_orig + yaw_flip|, |pitch_orig - pitch_flip|]

2. SightlineLaptopGaze.onnx  (MPIIFaceGaze resnet_simple, MIT weights via hysts/ptgaze, built-in Flip-TTA)
   - Input:  face_image  float32 [1, 3, 224, 224] RGB in [0, 1]
   - Output: gaze_angles float32 [1, 2] -> [yaw_deg, pitch_deg]
             gaze_embed  float32 [1, 6] -> normalized 6-D spatial-attention embedding
             flip_diff   float32 [1, 2] -> [|yaw_orig + yaw_flip|, |pitch_orig - pitch_flip|]

3. SightlineEyeGaze.onnx     (MPIIGaze resnet_preact binocular 36x60 eye-crop CNN, MIT weights via hysts/ptgaze)
   - Input:  eye_images  float32 [2, 1, 36, 60] grayscale in [0, 1] (0 = right eye mirrored, 1 = left eye)
             head_poses  float32 [2, 2]         [pitch_rad, yaw_rad]
   - Output: eye_gaze    float32 [2, 2] -> per-eye [yaw_deg, pitch_deg]
             eye_embed   float32 [1, 6] -> binocular averaged 6-D gaze-subspace embedding

100% cross-platform (no coremltools dependency) and numerically matched to the macOS CoreML models.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw
from safetensors.torch import load_file


# ---------------------------------------------------------------------------
# 1. GazeTR-Hybrid (yihuacheng/GazeTR ResNet-18 + 6-layer Transformer)
# ---------------------------------------------------------------------------

def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class GazeTRResNet(nn.Module):
    def __init__(self, block, layers, maps: int = 32):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=False)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(512, maps, 1),
            nn.BatchNorm2d(maps),
            nn.ReLU(inplace=False),
        )

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.conv(x)


class ExportFriendlyMultiheadAttention(nn.Module):
    """Exact drop-in replacement for nn.MultiheadAttention using pure matmul + softmax
    for fast execution on DirectML, CUDA, and CPU ONNX Runtime providers."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        q_in = query.transpose(0, 1)
        k_in = key.transpose(0, 1)
        v_in = value.transpose(0, 1)
        E = self.embed_dim
        w_q = self.in_proj_weight[0:E, :]
        w_k = self.in_proj_weight[E : 2 * E, :]
        w_v = self.in_proj_weight[2 * E : 3 * E, :]
        b_q = self.in_proj_bias[0:E]
        b_k = self.in_proj_bias[E : 2 * E]
        b_v = self.in_proj_bias[2 * E : 3 * E]

        q = F.linear(q_in, w_q, b_q).reshape(2, 50, self.num_heads, self.head_dim).transpose(1, 2)
        k = F.linear(k_in, w_k, b_k).reshape(2, 50, self.num_heads, self.head_dim).transpose(1, 2)
        v = F.linear(v_in, w_v, b_v).reshape(2, 50, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(2, 50, E)
        out = self.out_proj(out)
        return out.transpose(0, 1)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 512):
        super().__init__()
        self.self_attn = ExportFriendlyMultiheadAttention(d_model, nhead)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, src: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        q = src + pos
        src2 = self.self_attn(q, q, src)
        src = self.norm1(src + src2)
        src2 = self.linear2(F.relu(self.linear1(src)))
        return self.norm2(src + src2)


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer: TransformerEncoderLayer, num_layers: int, norm: nn.LayerNorm):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.norm = norm

    def forward(self, src: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, pos)
        return self.norm(output)


class GazeTRHybridCore(nn.Module):
    def __init__(self):
        super().__init__()
        maps = 32
        self.base_model = GazeTRResNet(BasicBlock, [2, 2, 2, 2], maps=maps)
        layer = TransformerEncoderLayer(maps, nhead=8, dim_feedforward=512)
        self.encoder = TransformerEncoder(layer, num_layers=6, norm=nn.LayerNorm(maps))
        self.cls_token = nn.Parameter(torch.randn(1, 1, maps))
        self.pos_embedding = nn.Embedding(50, maps)
        self.feed = nn.Linear(maps, 2)

    def forward_batch2(self, bgr01: torch.Tensor):
        feat = self.base_model(bgr01)  # [2, 32, 7, 7]
        tokens = feat.reshape(2, 32, 49).permute(2, 0, 1)  # [49, 2, 32]
        cls = torch.cat([self.cls_token, self.cls_token], dim=1)  # [1, 2, 32]
        seq = torch.cat([cls, tokens], dim=0)  # [50, 2, 32]
        pos = self.pos_embedding.weight.unsqueeze(1)  # [50, 1, 32]
        enc = self.encoder(seq, pos)  # [50, 2, 32]
        cls_out = enc[0]  # [2, 32]
        gaze = self.feed(cls_out)  # [2, 2]
        return gaze, cls_out


class SightlineGazeTRWrapper(nn.Module):
    def __init__(
        self,
        core: GazeTRHybridCore,
        proj: torch.Tensor,
        yaw_idx: int,
        pitch_idx: int,
        yaw_sign: float,
        pitch_sign: float,
    ) -> None:
        super().__init__()
        self.core = core
        self.register_buffer("proj", proj)
        self.yaw_idx = yaw_idx
        self.pitch_idx = pitch_idx
        self.yaw_sign = float(yaw_sign)
        self.pitch_sign = float(pitch_sign)
        self.rad2deg = 180.0 / float(np.pi)

    def forward(self, rgb01: torch.Tensor):
        r = rgb01[:, 0:1, :, :]
        g = rgb01[:, 1:2, :, :]
        b = rgb01[:, 2:3, :, :]
        bgr_orig = torch.cat([b, g, r], dim=1)
        bgr_flip = torch.flip(bgr_orig, dims=[3])
        x = torch.cat([bgr_orig, bgr_flip], dim=0)

        raw_gaze, cls_out = self.core.forward_batch2(x)
        y_o = raw_gaze[0:1, self.yaw_idx : self.yaw_idx + 1] * (self.yaw_sign * self.rad2deg)
        p_o = raw_gaze[0:1, self.pitch_idx : self.pitch_idx + 1] * (self.pitch_sign * self.rad2deg)
        y_f = raw_gaze[1:2, self.yaw_idx : self.yaw_idx + 1] * (self.yaw_sign * self.rad2deg)
        p_f = raw_gaze[1:2, self.pitch_idx : self.pitch_idx + 1] * (self.pitch_sign * self.rad2deg)

        yaw_deg = 0.5 * (y_o - y_f)
        pitch_deg = 0.5 * (p_o + p_f)
        gaze_angles = torch.cat([yaw_deg, pitch_deg], dim=1)
        flip_diff = torch.cat([torch.abs(y_o + y_f), torch.abs(p_o - p_f)], dim=1)

        cls_mean = torch.mean(cls_out, dim=0, keepdim=True)
        cls_norm = cls_mean / (torch.norm(cls_mean, dim=1, keepdim=True) + 1e-6)
        cls_embed = torch.matmul(cls_norm, self.proj)
        return gaze_angles, cls_embed, flip_diff


# ---------------------------------------------------------------------------
# 2. MPIIFaceGaze resnet_simple (hysts/ptgaze, MIT)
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
    def __init__(self, core: MPIIFaceGazeModel, proj: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        self.register_buffer("bgr_mean", torch.tensor([0.406, 0.456, 0.485]).view(1, 3, 1, 1))
        self.register_buffer("bgr_std", torch.tensor([0.225, 0.224, 0.229]).view(1, 3, 1, 1))
        self.register_buffer("proj", proj)
        self.rad2deg = 180.0 / float(np.pi)

    def forward(self, rgb01: torch.Tensor):
        r = rgb01[:, 0:1, :, :]
        g = rgb01[:, 1:2, :, :]
        b = rgb01[:, 2:3, :, :]
        bgr = torch.cat([b, g, r], dim=1)
        x_orig = (bgr - self.bgr_mean) / self.bgr_std
        x_flip = torch.flip(x_orig, dims=[3])
        x = torch.cat([x_orig, x_flip], dim=0)

        fmap = self.core.feature_extractor(x)
        attn = F.relu(self.core.conv(fmap))
        weighted = fmap * attn
        flat = weighted.reshape(2, 256 * 14 * 14)
        pred_rad = self.core.fc(flat)

        pitch_orig = pred_rad[0:1, 0:1] * self.rad2deg
        yaw_orig = pred_rad[0:1, 1:2] * self.rad2deg
        pitch_flip = pred_rad[1:2, 0:1] * self.rad2deg
        yaw_flip = pred_rad[1:2, 1:2] * self.rad2deg

        yaw_deg = 0.5 * (yaw_orig - yaw_flip)
        pitch_deg = 0.5 * (pitch_orig + pitch_flip)
        gaze_angles = torch.cat([yaw_deg, pitch_deg], dim=1)
        flip_diff = torch.cat([torch.abs(yaw_orig + yaw_flip), torch.abs(pitch_orig - pitch_flip)], dim=1)

        pooled = torch.mean(weighted, dim=(2, 3))
        pooled_mean = torch.mean(pooled, dim=0, keepdim=True)
        pooled_norm = pooled_mean / (torch.norm(pooled_mean, dim=1, keepdim=True) + 1e-6)
        gaze_embed = torch.matmul(pooled_norm, self.proj)
        return gaze_angles, gaze_embed, flip_diff


# ---------------------------------------------------------------------------
# 3. MPIIGaze resnet_preact binocular 36x60 eye-crop CNN (hysts/ptgaze, MIT)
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
    def __init__(self, core: MPIIGazeEyeModel, proj: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        self.register_buffer("proj", proj)
        self.rad2deg = 180.0 / float(np.pi)

    def forward(self, eye_images: torch.Tensor, head_poses: torch.Tensor):
        feat = self.core.forward_features(eye_images)
        pred_rad = self.core.fc(torch.cat([feat, head_poses], dim=1))
        pitch_deg = pred_rad[:, 0:1] * self.rad2deg
        yaw_deg = pred_rad[:, 1:2] * self.rad2deg
        eye_gaze = torch.cat([yaw_deg, pitch_deg], dim=1)

        mean_feat = torch.mean(feat, dim=0, keepdim=True)
        mean_norm = mean_feat / (torch.norm(mean_feat, dim=1, keepdim=True) + 1e-6)
        eye_embed = torch.matmul(mean_norm, self.proj)
        return eye_gaze, eye_embed


# ---------------------------------------------------------------------------
# Helpers & Export Pipeline
# ---------------------------------------------------------------------------

def make_synthetic_face(iris_dx: float = 0.0, iris_dy: float = 0.0) -> torch.Tensor:
    img = Image.new("RGB", (224, 224), (165, 138, 122))
    draw = ImageDraw.Draw(img)
    draw.ellipse([28, 12, 196, 218], fill=(208, 170, 146))
    draw.polygon([(112, 74), (100, 132), (124, 132)], fill=(186, 148, 125))
    draw.arc([84, 152, 140, 176], 10, 170, fill=(135, 76, 72), width=5)
    for cx in (62, 162):
        draw.arc([cx - 24, 52, cx + 24, 72], 190, 350, fill=(58, 42, 34), width=5)
        draw.ellipse([cx - 22, 69, cx + 22, 89], fill=(242, 240, 238), outline=(72, 54, 46), width=2)
        ix = cx + iris_dx
        iy = 79 + iris_dy
        draw.ellipse([ix - 9, iy - 9, ix + 9, iy + 9], fill=(74, 56, 44))
        draw.ellipse([ix - 4, iy - 4, ix + 4, iy + 4], fill=(16, 14, 14))
        draw.ellipse([ix + 2, iy - 3, ix + 4, iy - 1], fill=(248, 248, 255))
    arr = np.array(img, dtype=np.float32) / 255.0
    bgr = arr[:, :, ::-1].copy()
    return torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0)


def download_if_missing(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size < 10_000:
        print(f"Downloading {url} -> {dst.name}...")
        req = urllib.request.Request(url, headers={"User-Agent": "Sightline-ModelConvert/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
    print(f"Ready: {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
    return dst


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_single_file_onnx(
    model: nn.Module,
    example_inputs,
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    opset: int = 17,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch >= 2.5 defaults to dynamo=True which can emit external .data files;
    # prefer clean legacy TorchScript export when available and re-save strictly single-file.
    try:
        torch.onnx.export(model, example_inputs, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, example_inputs, str(out_path), **export_kwargs)

    # Ensure all weights are embedded inside a single self-contained .onnx file and pass checker.
    proto = onnx.load(str(out_path), load_external_data=True)
    onnx.save_model(proto, str(out_path), save_as_external_data=False)
    data_sidecar = Path(str(out_path) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()
    onnx.checker.check_model(str(out_path))


def verify_onnx_parity(
    onnx_path: Path,
    feed: dict[str, np.ndarray],
    pt_outputs: list[np.ndarray],
    output_names: list[str],
    label: str,
) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for _ in range(3):
        ort_out = sess.run(output_names, feed)
    t0 = time.perf_counter()
    iters = 15
    for _ in range(iters):
        ort_out = sess.run(output_names, feed)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters

    diffs = {}
    for name, ref, got in zip(output_names, pt_outputs, ort_out):
        max_diff = float(np.max(np.abs(ref - got)))
        diffs[name] = max_diff
        assert max_diff < 1e-3, f"[{label}] ONNX parity failed on {name}: max_diff={max_diff}"

    size_mb = onnx_path.stat().st_size / 1e6
    digest = sha256_file(onnx_path)
    diff_str = ", ".join(f"{k}={v:.6f}" for k, v in diffs.items())
    print(f"[{label}] ONNX Parity OK ({diff_str}) | {size_mb:.2f} MB | CPU avg={dt_ms:.2f} ms | sha256={digest[:16]}...")
    return {
        "filename": onnx_path.name,
        "size_bytes": onnx_path.stat().st_size,
        "sha256": digest,
    }


def export_gazetr(cache_dir: Path, out_dir: Path) -> dict:
    ckpt_path = download_if_missing(
        "https://drive.usercontent.google.com/download?id=1WEiKZ8Ga0foNmxM7xFabI4D5ajThWAWj&export=download&confirm=t",
        cache_dir / "gazetr_eth.pt",
    )
    raw_sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
        raw_sd = raw_sd["state_dict"]
    clean_sd = {k.replace("module.", ""): v for k, v in raw_sd.items()}

    core = GazeTRHybridCore()
    missing, unexpected = core.load_state_dict(clean_sd, strict=True)
    assert not missing and not unexpected
    core.eval()

    with torch.no_grad():
        def probe_raw(dx: float, dy: float):
            img = make_synthetic_face(dx, dy)
            g, _ = core.forward_batch2(torch.cat([img, img], dim=0))
            return g[0:1]

        g_right = probe_raw(-6.0, 0.0)
        g_left = probe_raw(+6.0, 0.0)
        g_up = probe_raw(0.0, -4.0)
        g_down = probe_raw(0.0, +4.0)

    d_rl = (g_right - g_left)[0].numpy()
    d_ud = (g_up - g_down)[0].numpy()
    yaw_idx = int(np.argmax(np.abs(d_rl)))
    pitch_idx = 1 - yaw_idx
    yaw_sign = 1.0 if d_rl[yaw_idx] >= 0 else -1.0
    pitch_sign = 1.0 if d_ud[pitch_idx] >= 0 else -1.0

    W_feed = core.feed.weight.detach()
    W_enc = core.encoder.layers[-1].linear2.weight.detach().T
    W_comb = torch.cat([W_feed * 12.0, W_enc / (W_enc.norm() + 1e-6)], dim=0)
    _, _, Vh = torch.linalg.svd(W_comb, full_matrices=False)
    proj = Vh[:8, :].T.contiguous()

    wrapper = SightlineGazeTRWrapper(core, proj, yaw_idx, pitch_idx, yaw_sign, pitch_sign).eval()

    def rgb_tensor(dx: float, dy: float) -> torch.Tensor:
        bgr = make_synthetic_face(dx, dy)
        return bgr[:, [2, 1, 0], :, :].contiguous()

    with torch.no_grad():
        a_r, _, _ = wrapper(rgb_tensor(-6.0, 0.0))
        a_l, _, _ = wrapper(rgb_tensor(+6.0, 0.0))
        a_u, _, _ = wrapper(rgb_tensor(0.0, -4.0))
        a_d, _, _ = wrapper(rgb_tensor(0.0, +4.0))
        assert a_r[0, 0] > a_l[0, 0], "Expected +yaw = user looking RIGHT"
        assert a_u[0, 1] > a_d[0, 1], "Expected +pitch = user looking UP"

    torch.manual_seed(42)
    example = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        pt_out = [t.numpy() for t in wrapper(example)]

    onnx_path = out_dir / "SightlineGazeTR.onnx"
    export_single_file_onnx(
        wrapper,
        example,
        onnx_path,
        input_names=["face_image"],
        output_names=["gaze_angles", "cls_embed", "flip_diff"],
    )
    return verify_onnx_parity(
        onnx_path,
        {"face_image": example.numpy()},
        pt_out,
        ["gaze_angles", "cls_embed", "flip_diff"],
        "GazeTR+FlipTTA",
    )


def export_laptop_gaze(cache_dir: Path, out_dir: Path) -> dict:
    ckpt = download_if_missing(
        "https://huggingface.co/hysts/ptgaze-mpiifacegaze-resnet-simple/resolve/main/model.safetensors",
        cache_dir / "mpiifacegaze_resnet_simple.safetensors",
    )
    core = MPIIFaceGazeModel()
    sd = load_file(str(ckpt))
    missing, unexpected = core.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    core.eval()

    W = core.fc.weight.detach().view(2, 256, 196).permute(0, 2, 1).reshape(-1, 256)
    _, _, Vh = torch.linalg.svd(W, full_matrices=False)
    proj = Vh[:6, :].T.contiguous()

    wrapper = SightlineLaptopGazeWrapper(core, proj).eval()
    torch.manual_seed(42)
    example = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        pt_out = [t.numpy() for t in wrapper(example)]

    onnx_path = out_dir / "SightlineLaptopGaze.onnx"
    export_single_file_onnx(
        wrapper,
        example,
        onnx_path,
        input_names=["face_image"],
        output_names=["gaze_angles", "gaze_embed", "flip_diff"],
    )
    return verify_onnx_parity(
        onnx_path,
        {"face_image": example.numpy()},
        pt_out,
        ["gaze_angles", "gaze_embed", "flip_diff"],
        "MPIIFaceGaze+FlipTTA",
    )


def export_eye_gaze(cache_dir: Path, out_dir: Path) -> dict:
    ckpt = download_if_missing(
        "https://huggingface.co/hysts/ptgaze-mpiigaze-resnet-preact/resolve/main/model.safetensors",
        cache_dir / "mpiigaze_resnet_preact.safetensors",
    )
    core = MPIIGazeEyeModel()
    sd = load_file(str(ckpt))
    missing, unexpected = core.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    core.eval()

    W_fc = core.fc.weight.detach()[:, :64]
    W_conv = core.stage3.block1.conv2.weight.detach().reshape(64, -1).T
    W_comb = torch.cat([W_fc * 10.0, W_conv / (W_conv.norm() + 1e-6)], dim=0)
    _, _, Vh = torch.linalg.svd(W_comb, full_matrices=False)
    proj = Vh[:6, :].T.contiguous()

    wrapper = SightlineEyeGazeWrapper(core, proj).eval()
    torch.manual_seed(42)
    ex_img = torch.rand(2, 1, 36, 60)
    ex_pose = torch.zeros(2, 2)
    with torch.no_grad():
        pt_out = [t.numpy() for t in wrapper(ex_img, ex_pose)]

    onnx_path = out_dir / "SightlineEyeGaze.onnx"
    export_single_file_onnx(
        wrapper,
        (ex_img, ex_pose),
        onnx_path,
        input_names=["eye_images", "head_poses"],
        output_names=["eye_gaze", "eye_embed"],
    )
    return verify_onnx_parity(
        onnx_path,
        {"eye_images": ex_img.numpy(), "head_poses": ex_pose.numpy()},
        pt_out,
        ["eye_gaze", "eye_embed"],
        "MPIIGaze-Eye",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Sightline neural gaze ensemble to ONNX.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "desktop" / "models",
        help="Destination directory for exported .onnx files and manifest.json",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "sightline_onnx_cache",
        help="Temporary download cache directory for upstream checkpoints",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "models": [
            export_gazetr(args.cache_dir, args.out_dir),
            export_laptop_gaze(args.cache_dir, args.out_dir),
            export_eye_gaze(args.cache_dir, args.out_dir),
        ]
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported 3 ONNX gaze models + manifest -> {args.out_dir}")


if __name__ == "__main__":
    main()

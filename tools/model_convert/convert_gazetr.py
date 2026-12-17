"""Convert GazeTR-Hybrid (ResNet-18 + 6-layer Transformer, ETH-XGaze pretrained, 4.00 deg MPIIFaceGaze MAE)
to CoreML FP16 (`Resources/SightlineGazeTR.mlmodelc`) with built-in batch=2 Horizontal-Flip Test-Time Augmentation!

Architecture matches yihuacheng/GazeTR (ICPR 2022) strictly (strict=True checkpoint loading),
while implementing explicit ANE-friendly multi-head self-attention (avoiding PyTorch MHA trace ops
that fall back to CPU on CoreML) and empirically verifying yaw/pitch sign conventions on synthetic faces.

Outputs:
  - gaze_angles [1, 2] -> canonical [yaw_deg, pitch_deg] (+yaw = user looking RIGHT, +pitch = UP)
  - cls_embed   [1, 8] -> top-8 SVD readout of the 32-D Transformer CLS gaze token
  - flip_diff   [1, 2] -> [|yaw_orig + yaw_flip|, |pitch_orig - pitch_flip|] (epistemic uncertainty)
"""

from pathlib import Path
import copy
import math
import subprocess
import time
import urllib.request

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# Exact yihuacheng/GazeTR ResNet-18 + 6-layer Transformer (CoreML-clean MHA)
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


class ANEFriendlyMultiheadAttention(nn.Module):
    """Exact drop-in replacement for nn.MultiheadAttention (same parameter names:
    in_proj_weight, in_proj_bias, out_proj.weight, out_proj.bias) using pure matmul + softmax
    so CoreML executes 100% on Apple Neural Engine with zero unsupported fused MHA ops."""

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
        # Inputs: [50, 2, 32] -> transpose to [2, 50, 32] (static shapes for 100% ANE fusion)
        q_in = query.transpose(0, 1)
        k_in = key.transpose(0, 1)
        v_in = value.transpose(0, 1)
        E = self.embed_dim
        w_q = self.in_proj_weight[0:E, :]
        w_k = self.in_proj_weight[E:2 * E, :]
        w_v = self.in_proj_weight[2 * E:3 * E, :]
        b_q = self.in_proj_bias[0:E]
        b_k = self.in_proj_bias[E:2 * E]
        b_v = self.in_proj_bias[2 * E:3 * E]

        q = F.linear(q_in, w_q, b_q).reshape(2, 50, self.num_heads, self.head_dim).transpose(1, 2)
        k = F.linear(k_in, w_k, b_k).reshape(2, 50, self.num_heads, self.head_dim).transpose(1, 2)
        v = F.linear(v_in, w_v, b_v).reshape(2, 50, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)  # [2, 8, 50, 4]
        out = out.transpose(1, 2).reshape(2, 50, E)
        out = self.out_proj(out)
        return out.transpose(0, 1)   # [50, 2, 32]


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 512):
        super().__init__()
        self.self_attn = ANEFriendlyMultiheadAttention(d_model, nhead)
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

    def forward_raw(self, bgr01: torch.Tensor):
        # bgr01: [B, 3, 224, 224] in [0, 1] (matching GazeTR cv2.imread + ToTensor)
        feat = self.base_model(bgr01)                  # [B, 32, 7, 7]
        B = int(feat.shape[0])
        tokens = feat.reshape(B, 32, 49).permute(2, 0, 1)  # [49, B, 32]
        cls = self.cls_token.repeat(1, B, 1)
        seq = torch.cat([cls, tokens], dim=0)          # [50, B, 32]
        pos = self.pos_embedding.weight.unsqueeze(1)   # [50, 1, 32]
        enc = self.encoder(seq, pos)                   # [50, B, 32]
        cls_out = enc[0]                               # [B, 32]
        gaze = self.feed(cls_out)                      # [B, 2]
        return gaze, cls_out

    def forward_batch2(self, bgr01: torch.Tensor):
        # Static batch=2 forward path for clean CoreML ANE trace (zero dynamic shape ops)
        feat = self.base_model(bgr01)                  # [2, 32, 7, 7]
        tokens = feat.reshape(2, 32, 49).permute(2, 0, 1)  # [49, 2, 32]
        cls = torch.cat([self.cls_token, self.cls_token], dim=1)  # [1, 2, 32]
        seq = torch.cat([cls, tokens], dim=0)          # [50, 2, 32]
        pos = self.pos_embedding.weight.unsqueeze(1)   # [50, 1, 32]
        enc = self.encoder(seq, pos)                   # [50, 2, 32]
        cls_out = enc[0]                               # [2, 32]
        gaze = self.feed(cls_out)                      # [2, 2]
        return gaze, cls_out


class SightlineGazeTRWrapper(nn.Module):
    """Wraps GazeTR-Hybrid with RGB->BGR conversion, built-in batch=2 Horizontal-Flip TTA,
    verified canonical degree signs (+yaw = user looking RIGHT, +pitch = UP), and an 8-D CLS embedding."""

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
        self.register_buffer("proj", proj)  # [32, 8]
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
        x = torch.cat([bgr_orig, bgr_flip], dim=0)     # [2, 3, 224, 224]

        raw_gaze, cls_out = self.core.forward_batch2(x)  # [2, 2], [2, 32]
        y_o = raw_gaze[0:1, self.yaw_idx:self.yaw_idx + 1] * (self.yaw_sign * self.rad2deg)
        p_o = raw_gaze[0:1, self.pitch_idx:self.pitch_idx + 1] * (self.pitch_sign * self.rad2deg)
        y_f = raw_gaze[1:2, self.yaw_idx:self.yaw_idx + 1] * (self.yaw_sign * self.rad2deg)
        p_f = raw_gaze[1:2, self.pitch_idx:self.pitch_idx + 1] * (self.pitch_sign * self.rad2deg)

        # Equivariant Horizontal-Flip TTA: mirror negates yaw, preserves pitch
        yaw_deg = 0.5 * (y_o - y_f)
        pitch_deg = 0.5 * (p_o + p_f)
        gaze_angles = torch.cat([yaw_deg, pitch_deg], dim=1)

        flip_diff = torch.cat([torch.abs(y_o + y_f), torch.abs(p_o - p_f)], dim=1)

        cls_mean = torch.mean(cls_out, dim=0, keepdim=True)  # [1, 32]
        cls_norm = cls_mean / (torch.norm(cls_mean, dim=1, keepdim=True) + 1e-6)
        cls_embed = torch.matmul(cls_norm, self.proj)        # [1, 8]
        return gaze_angles, cls_embed, flip_diff


def make_synthetic_face(iris_dx: float = 0.0, iris_dy: float = 0.0) -> torch.Tensor:
    """Renders a realistic canonical 224x224 face (MPIIFaceGaze / ETH-XGaze framing:
    inter-ocular ~100 px at y=79) with shifted irises to verify model sign conventions empirically."""
    img = Image.new("RGB", (224, 224), (165, 138, 122))
    draw = ImageDraw.Draw(img)
    # Face oval + forehead shading + brows + nose + mouth
    draw.ellipse([28, 12, 196, 218], fill=(208, 170, 146))
    draw.polygon([(112, 74), (100, 132), (124, 132)], fill=(186, 148, 125))
    draw.arc([84, 152, 140, 176], 10, 170, fill=(135, 76, 72), width=5)
    for cx in (62, 162):
        # Eyebrow
        draw.arc([cx - 24, 52, cx + 24, 72], 190, 350, fill=(58, 42, 34), width=5)
        # Sclera almond
        draw.ellipse([cx - 22, 69, cx + 22, 89], fill=(242, 240, 238), outline=(72, 54, 46), width=2)
        # Iris + pupil shifted by (iris_dx, iris_dy) in image coords
        ix = cx + iris_dx
        iy = 79 + iris_dy
        draw.ellipse([ix - 9, iy - 9, ix + 9, iy + 9], fill=(74, 56, 44))
        draw.ellipse([ix - 4, iy - 4, ix + 4, iy + 4], fill=(16, 14, 14))
        draw.ellipse([ix + 2, iy - 3, ix + 4, iy - 1], fill=(248, 248, 255))
    arr = np.array(img, dtype=np.float32) / 255.0
    # Return BGR [1, 3, 224, 224]
    bgr = arr[:, :, ::-1].copy()
    return torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0)


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    resources_dir = root / "Resources"
    resources_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path("/tmp/sightline-models/gazetr_eth.pt")
    if not ckpt_path.exists():
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading GazeTR-Hybrid ETH-XGaze checkpoint...")
        urllib.request.urlretrieve(
            "https://drive.usercontent.google.com/download?id=1WEiKZ8Ga0foNmxM7xFabI4D5ajThWAWj&export=download&confirm=t",
            ckpt_path,
        )

    raw_sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
        raw_sd = raw_sd["state_dict"]
    # Strip any DataParallel "module." prefix
    clean_sd = {k.replace("module.", ""): v for k, v in raw_sd.items()}
    print(f"[GazeTR] Loaded checkpoint with {len(clean_sd)} keys")

    core = GazeTRHybridCore()
    missing, unexpected = core.load_state_dict(clean_sd, strict=True)
    print(f"[GazeTR] strict=True loaded (missing={len(missing)}, unexpected={len(unexpected)})")
    core.eval()

    # Empirically determine output channel order (yaw vs pitch) and signs on synthetic faces!
    # User looking RIGHT -> iris shifts IMAGE-LEFT (iris_dx = -6 px).
    # User looking UP    -> iris shifts IMAGE-UP   (iris_dy = -4 px).
    with torch.no_grad():
        def probe_raw(dx: float, dy: float):
            img = make_synthetic_face(dx, dy)
            g, _ = core.forward_batch2(torch.cat([img, img], dim=0))
            return g[0:1]
        g_center = probe_raw(0.0, 0.0)
        g_right = probe_raw(-6.0, 0.0)
        g_left = probe_raw(+6.0, 0.0)
        g_up = probe_raw(0.0, -4.0)
        g_down = probe_raw(0.0, +4.0)

    d_rl = (g_right - g_left)[0].numpy()  # delta when shifting look LEFT -> RIGHT
    d_ud = (g_up - g_down)[0].numpy()     # delta when shifting look DOWN -> UP
    print(f"[GazeTR] Synthetic probe: center={g_center[0].numpy()}, right-left={d_rl}, up-down={d_ud}")

    yaw_idx = int(np.argmax(np.abs(d_rl)))
    pitch_idx = 1 - yaw_idx
    yaw_sign = 1.0 if d_rl[yaw_idx] >= 0 else -1.0
    pitch_sign = 1.0 if d_ud[pitch_idx] >= 0 else -1.0
    print(f"[GazeTR] Canonical mapping: yaw_idx={yaw_idx} (sign={yaw_sign:+.0f}), pitch_idx={pitch_idx} (sign={pitch_sign:+.0f})")

    # Build clean 8-D readout subspace of the 32-D CLS token led by feed.weight [2, 32] + last encoder layer
    W_feed = core.feed.weight.detach()                 # [2, 32]
    W_enc = core.encoder.layers[-1].linear2.weight.detach().T  # [512, 32]
    W_comb = torch.cat([W_feed * 12.0, W_enc / (W_enc.norm() + 1e-6)], dim=0)
    _, _, Vh = torch.linalg.svd(W_comb, full_matrices=False)
    proj = Vh[:8, :].T.contiguous()                    # [32, 8]

    wrapper = SightlineGazeTRWrapper(core, proj, yaw_idx, pitch_idx, yaw_sign, pitch_sign).eval()

    # Verify wrapped equivariant signs directly!
    def rgb_tensor(dx: float, dy: float) -> torch.Tensor:
        bgr = make_synthetic_face(dx, dy)
        return bgr[:, [2, 1, 0], :, :].contiguous()

    with torch.no_grad():
        a_r, _, f_r = wrapper(rgb_tensor(-6.0, 0.0))
        a_l, _, f_l = wrapper(rgb_tensor(+6.0, 0.0))
        a_u, _, f_u = wrapper(rgb_tensor(0.0, -4.0))
        a_d, _, f_d = wrapper(rgb_tensor(0.0, +4.0))
        print(f"[GazeTR+FlipTTA] Look RIGHT: yaw={a_r[0,0]:+.2f}°, Look LEFT: yaw={a_l[0,0]:+.2f}°")
        print(f"[GazeTR+FlipTTA] Look UP:  pitch={a_u[0,1]:+.2f}°, Look DOWN: pitch={a_d[0,1]:+.2f}°")
        assert a_r[0, 0] > a_l[0, 0], "Expected +yaw = user looking RIGHT"
        assert a_u[0, 1] > a_d[0, 1], "Expected +pitch = user looking UP"

    example = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        ref_ang, ref_emb, ref_diff = wrapper(example)
        traced = torch.jit.trace(wrapper, example)
        tr_ang, tr_emb, tr_diff = traced(example)
        assert torch.allclose(ref_ang, tr_ang, atol=1e-5)
        assert torch.allclose(ref_emb, tr_emb, atol=1e-5)
        assert torch.allclose(ref_diff, tr_diff, atol=1e-5)

    mlpkg = resources_dir / "SightlineGazeTR.mlpackage"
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
            ct.TensorType(name="cls_embed"),
            ct.TensorType(name="flip_diff"),
        ],
    )
    mlmodel.author = "Sightline (GazeTR-Hybrid ResNet-18 + 6-layer Transformer + Horizontal-Flip TTA, ETH-XGaze pretrained)"
    mlmodel.short_description = "Hybrid CNN-Transformer 3D gaze estimator with built-in batch=2 Flip-TTA + 8-D CLS embedding"
    mlmodel.save(str(mlpkg))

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
    diff_emb = float(np.max(np.abs(np.array(out["cls_embed"]).reshape(-1) - pt_emb.numpy().reshape(-1))))
    diff_flp = float(np.max(np.abs(np.array(out["flip_diff"]).reshape(-1) - pt_diff.numpy().reshape(-1))))
    print(f"[GazeTR+FlipTTA] CoreML Parity: angles={diff_ang:.4f} deg, embed={diff_emb:.4f}, flip_diff={diff_flp:.4f}, avg latency={dt_ms:.2f} ms")

    subprocess.run(["xcrun", "coremlcompiler", "compile", str(mlpkg), str(resources_dir)], check=True)
    print(f"✅ Compiled -> {resources_dir / 'SightlineGazeTR.mlmodelc'}")


if __name__ == "__main__":
    main()

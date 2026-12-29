"""Mang CNN tu viet bang PyTorch thuan (random init, khong dung pretrained) de du doan
diem tiep dat giua hai ban chan cua VDV san gan.

Dau vao 5 kenh it phu thuoc mau san (court-invariant):
    0: |Delta L| / 255.0   (chenh lech do sang voi nen trung vi)
    1: |Delta a| / 128.0   (chenh lech sac do xanh la - do)
    2: |Delta b| / 128.0   (chenh lech sac do xanh duong - vang)
    3: mask / 255.0        (mat na tien canh VDV da khu bong do)
    4: coord_y in [0, 1]   (toa do doc chuan hoa giup mang biet phia duoi la ban chan)

Kien truc NearFootSEResNet:
    - GroupNorm(8, ch) thay cho BatchNorm de khong bi lech domain khi sang san mau khac.
    - Residual block + Squeeze-and-Excitation (SE) de tap trung vao kenh hinh dang & mat na.
    - SpatialSoftArgmax2d (DSNT) xuat truc tiep toa do lien tuc (x, y) chuan hoa trong [0, 1]
      kem ban do xac suat 16x16.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_5ch_input(rgb_bgr: np.ndarray, bg_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Tao tensor numpy (5, H, W) float32 trong khoang [0, 1] tu cap anh RGB/BG/Mask."""
    h, w = rgb_bgr.shape[:2]
    f_lab = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    dl = np.clip(np.abs(f_lab[:, :, 0] - b_lab[:, :, 0]) / 255.0, 0.0, 1.0)
    da = np.clip(np.abs(f_lab[:, :, 1] - b_lab[:, :, 1]) / 128.0, 0.0, 1.0)
    db = np.clip(np.abs(f_lab[:, :, 2] - b_lab[:, :, 2]) / 128.0, 0.0, 1.0)
    m = (mask.astype(np.float32) / 255.0).clip(0.0, 1.0)
    coord_y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    coord_y = np.repeat(coord_y, w, axis=1)

    return np.stack([dl, da, db, m, coord_y], axis=0).astype(np.float32)


class SEBlock(nn.Module):
    """Khoi Squeeze-and-Excitation nhe giup dieu chinh trong so tung kenh."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


def _make_norm(channels: int, norm_type: str = "gn", groups: int = 8) -> nn.Module:
    """Tao lop chuan hoa GroupNorm (mac dinh, on dinh khi doi mau san) hoac BatchNorm (doi chung ablation)."""
    if norm_type == "bn":
        return nn.BatchNorm2d(channels)
    g = min(groups, channels)
    while channels % g != 0:
        g -= 1
    return nn.GroupNorm(g, channels)


class ResBlockGN(nn.Module):
    """Residual block dung GroupNorm(8) (hoac BatchNorm2d khi ablation) + SiLU + SE."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, groups: int = 8, norm_type: str = "gn") -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = _make_norm(out_ch, norm_type=norm_type, groups=groups)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = _make_norm(out_ch, norm_type=norm_type, groups=groups)
        self.se = SEBlock(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _make_norm(out_ch, norm_type=norm_type, groups=groups),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        out = self.se(out)
        return F.silu(out + self.shortcut(x))


class SpatialSoftArgmax2d(nn.Module):
    """Chuyen ban do heatmap logits (B, 1, H, W) thanh toa do ky vong (x, y) trong [0, 1]."""

    def __init__(self, height: int = 16, width: int = 16, temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = temperature
        xs = torch.linspace(0.0, 1.0, width, dtype=torch.float32)
        ys = torch.linspace(0.0, 1.0, height, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", xx.reshape(1, 1, height, width).contiguous().clone())
        self.register_buffer("grid_y", yy.reshape(1, 1, height, width).contiguous().clone())

    def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = logits.shape
        if c != 1:
            raise ValueError(f"Ky vong 1 kenh heatmap, nhan duoc {c}")
        flat = (logits / self.temperature).reshape(b, -1)
        log_prob = F.log_softmax(flat, dim=-1).reshape(b, 1, h, w)
        prob = torch.exp(log_prob)
        exp_x = torch.sum(prob * self.grid_x, dim=(2, 3))
        exp_y = torch.sum(prob * self.grid_y, dim=(2, 3))
        coords = torch.cat([exp_x, exp_y], dim=1)  # (B, 2) -> [x, y]
        return coords, log_prob


class NearFootSEResNet(nn.Module):
    """Mang Residual Encoder + Spatial Soft-Argmax nhe (505,017 tham so) tu khoi tao ngau nhien."""

    def __init__(self, in_channels: int = 5, base_ch: int = 32, heatmap_size: int = 16, norm_type: str = "gn") -> None:
        super().__init__()
        self.norm_type = norm_type
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, kernel_size=3, stride=2, padding=1, bias=False),  # 128 -> 64
            _make_norm(base_ch, norm_type=norm_type),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ResBlockGN(base_ch, base_ch, stride=1, norm_type=norm_type)             # 64
        self.stage2 = ResBlockGN(base_ch, base_ch * 2, stride=2, norm_type=norm_type)         # 32
        self.stage3 = ResBlockGN(base_ch * 2, base_ch * 2, stride=1, norm_type=norm_type)     # 32
        self.stage4 = ResBlockGN(base_ch * 2, base_ch * 3, stride=2, norm_type=norm_type)     # 16
        self.stage5 = ResBlockGN(base_ch * 3, base_ch * 3, stride=1, norm_type=norm_type)     # 16

        self.head = nn.Sequential(
            nn.Conv2d(base_ch * 3, base_ch, kernel_size=3, padding=1, bias=False),
            _make_norm(base_ch, norm_type=norm_type),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, 1, kernel_size=1),
        )
        self.soft_argmax = SpatialSoftArgmax2d(height=heatmap_size, width=heatmap_size, temperature=1.0)
        self._init_weights()

    def _init_weights(self) -> None:
        """Khoi tao ngau nhien (Kaiming Normal) tu dau, tuyet doi khong dung pretrained."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.stem(x)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)
        feat = self.stage5(feat)
        logits = self.head(feat)
        return self.soft_argmax(logits)


@torch.no_grad()
def predict_with_flip_tta(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Du doan co Test-Time Augmentation lat ngang de giam nhieu cuc bo."""
    coords_orig, _ = model(x)
    x_flip = torch.flip(x, dims=[3])
    coords_flip, _ = model(x_flip)
    coords_flip_back = coords_flip.clone()
    coords_flip_back[:, 0] = 1.0 - coords_flip_back[:, 0]
    return 0.5 * (coords_orig + coords_flip_back)


def _prob_spread_norm(log_prob: torch.Tensor, grid_x: torch.Tensor, grid_y: torch.Tensor) -> torch.Tensor:
    """Tinh do lech chuan khong gian cua ban do xac suat Soft-Argmax (nho = tu tin cao)."""
    prob = torch.exp(log_prob)
    ex = torch.sum(prob * grid_x, dim=(2, 3), keepdim=True)
    ey = torch.sum(prob * grid_y, dim=(2, 3), keepdim=True)
    var = torch.sum(prob * ((grid_x - ex) ** 2 + (grid_y - ey) ** 2), dim=(2, 3))
    return torch.sqrt(torch.clamp(var, min=0.0)).squeeze(1)


@torch.no_grad()
def predict_with_flip_tta_with_conf(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Du doan Flip-TTA kem diem tin cay [0, 1] tu do phan tan ban do xac suat 16x16."""
    coords_orig, lp_orig = model(x)
    x_flip = torch.flip(x, dims=[3])
    coords_flip, lp_flip = model(x_flip)
    coords_flip_back = coords_flip.clone()
    coords_flip_back[:, 0] = 1.0 - coords_flip_back[:, 0]
    coords = 0.5 * (coords_orig + coords_flip_back)

    sa = model.soft_argmax
    sp1 = _prob_spread_norm(lp_orig, sa.grid_x, sa.grid_y)
    sp2 = _prob_spread_norm(lp_flip, sa.grid_x, sa.grid_y)
    spread = 0.5 * (sp1 + sp2)
    conf = torch.clamp(1.0 - spread / 0.25, 0.0, 1.0)
    return coords, conf


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = NearFootSEResNet()
    dummy = torch.randn(2, 5, 128, 128)
    xy, lp = net(dummy)
    print(f"NearFootSEResNet params: {count_parameters(net):,} | coords={tuple(xy.shape)} | log_prob={tuple(lp.shape)}")

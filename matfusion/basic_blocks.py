from typing import Optional, Tuple, List
import math
import torch
import torch.nn as nn


class ConvNeXtBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dw_size: int = 7,
        activation: str = "gelu",
        feature_mult: int = 4,
        dropout: Optional[float] = None,
        cond_activation: bool = True,
    ):
        super().__init__()
        self.dw = nn.Conv2d(in_dim, out_dim, kernel_size=dw_size, groups=in_dim) # padding=3
        self.gn = nn.GroupNorm(32, out_dim)
        self.dropout = nn.Dropout(dropout) if dropout is not None else nn.Identity()
        self.pw1 = nn.Conv2d(out_dim, feature_mult * out_dim, kernel_size=1)
        self.act = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.pw2 = nn.Conv2d(feature_mult * out_dim, out_dim, kernel_size=1)
        if in_dim != out_dim:
            self.res_conv = nn.Conv2d(in_dim, out_dim, kernel_size=1)

    def forward(self, x, cond: Optional[torch.Tensor] = None):
        # x.shape = N x C x H x W
        out = self.dw(x)
        out = self.gn(out)
        out = self.dropout(out)
        out = self.pw1(out)
        out = self.act(out)
        out = self.pw2(out)
        if x.shape[1] != out.shape[1]:
            x = self.res_conv(x)
        return x + out


class ConvNeXtTransposeBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dw_size: int = 7,
        activation: str = "gelu",
        feature_mult: int = 4,
        dropout: Optional[float] = None,
        cond_activation: bool = True,
    ):
        super().__init__()
        self.dw = nn.Conv2d(in_dim, out_dim, kernel_size=dw_size, groups=in_dim)
        self.gn = nn.GroupNorm(32, out_dim)
        self.dropout = nn.Dropout(dropout) if dropout is not None else nn.Identity()
        self.pw1 = nn.ConvTranspose2d(out_dim, feature_mult * out_dim, kernel_size=1)
        self.act = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.pw2 = nn.ConvTranspose2d(feature_mult * out_dim, out_dim, kernel_size=1)
        if in_dim != out_dim:
            self.res_conv = nn.ConvTranspose2d(in_dim, out_dim, kernel_size=1)

    def forward(self, x, cond: Optional[torch.Tensor] = None):
        # x.shape = N x C x H x W
        out = self.dw(x)
        out = self.gn(out)
        out = self.dropout(out)
        out = self.pw1(out)
        out = self.act(out)
        out = self.pw2(out)
        if x.shape[1] != out.shape[1]:
            x = self.res_conv(x)
        return x + out


class SpatialAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.norm = nn.GroupNorm(32, dim)
        self.qkv = nn.Conv1d(dim, dim * 3, kernel_size=1)
        self.proj = nn.Conv1d(dim, dim, kernel_size=1)
        self.num_heads = num_heads

    def forward(self, x):
        # x.shape =  (B, C, H, W)
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        x = x.view(b, c, h*w)  # (B, C, N)
        qkv = self.qkv(x)  # (B, 3C, N)
        q, k, v = torch.chunk(qkv, 3, dim=1)
        # Split heads
        def _split_heads(t):
            # (B, C, N) -> (B, heads, Ch, N)
            return t.view(b, self.num_heads, c // self.num_heads, h*w)
        q, k, v = _split_heads(q), _split_heads(k), _split_heads(v)
        scale = 1.0 / math.sqrt((c // self.num_heads))
        attn = torch.einsum('bhcn,bhcm->bhnm', q, k) * scale  # (B, heads, N, N)
        attn = torch.softmax(attn, dim=-1)
        out = torch.einsum('bhnm,bhcm->bhcn', attn, v)
        out = out.reshape(b, c, h*w)
        out = self.proj(out)
        out = out.view(b, c, h, w)
        return x_in + out

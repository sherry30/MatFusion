import torch
import math
import torch.nn as nn
import torch.nn.functional as F


def fourier_time_embedding(timesteps: torch.Tensor, dim=512, max_period=10000):
    """
    sinusoidal / Fourier embedding for scalar timesteps.
    timesteps: (B,) float or long
    returns: (B, dim)
    """
    device = timesteps.device
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, device=device) / half)
    args = timesteps[:, None].float() * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0,1))
    return emb  # (B, dim)


def expand_input_conv(conv: nn.Conv2d, extra_in: int) -> nn.Conv2d:
    old = conv
    new_in = old.in_channels + extra_in
    new = nn.Conv2d(new_in, old.out_channels, kernel_size=old.kernel_size,
                    stride=old.stride, padding=old.padding, bias=(old.bias is not None))
    # Copy old weights
    with torch.no_grad():
        new.weight[:, :old.in_channels, ...].copy_(old.weight)
        # initialize new input channels to zero
        new.weight[:, old.in_channels:, ...].zero_()
        if old.bias is not None:
            new.bias.copy_(old.bias)
    return new

# diffusion_torch.py
import math
from functools import lru_cache
from dataclasses import dataclass
from typing import Optional, Callable, Tuple

import torch
import torch.nn.functional as F


@dataclass
class DiffusionSettings:
    sampler: str = "euler_a"
    steps: int = 20
    guidance_scale: Optional[float] = None
    derivative_mult: float = 1.0
    sigma_up_mult: float = 1.0
    eta: float = 1.0
    animation: bool = False
    match_color: bool = False
    match_reflectance: bool = False
    late_match: bool = True


class DiffusionTorch:
    def __init__(
        self,
        predict: str = "velocity",
        condition: str = "none",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        num_train_steps: int = 1000,
        max_period: int = 10000,
        timestep_channels: int = 32,
        timestep_mult: float = 1.0,
        zero_snr: bool = False,
    ):
        self.predict = predict
        self.condition = condition
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.num_train_steps = num_train_steps
        self.max_period = max_period
        self.timestep_channels = timestep_channels
        self.timestep_mult = timestep_mult
        self.zero_snr = zero_snr

        # precompute arrays as torch tensors on cpu (moved to device at call time)
        betas = torch.linspace(self.beta_start, self.beta_end, steps=self.num_train_steps)
        if self.zero_snr:
            # replicate same behavior as JAX zero_snr handling (rare)
            alphas = 1.0 - betas
            alphas_cumprod = torch.cumprod(alphas, dim=0)
            alphas_bar_sqrt = torch.sqrt(alphas_cumprod)
            a0 = alphas_bar_sqrt[0].item()
            aT = alphas_bar_sqrt[-1].item()
            alphas_bar_sqrt = alphas_bar_sqrt - aT
            alphas_bar_sqrt = alphas_bar_sqrt * (a0) / (a0 - aT)
            alphas_bar = alphas_bar_sqrt ** 2
            alphas = torch.cat([alphas_bar[:1], alphas_bar[1:] / alphas_bar[:-1]])
            betas = 1 - alphas
        self.betas = betas
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.betas_cumprod = 1 - self.alphas_cumprod
        self.sigmas = torch.sqrt(self.betas_cumprod / self.alphas_cumprod)
        self.signal_weight = torch.sqrt(self.alphas_cumprod)
        self.noise_weight = torch.sqrt(self.betas_cumprod)

    @lru_cache(maxsize=128)
    def sincos_encode(self, t: int) -> torch.Tensor:
        half_dim = self.timestep_channels // 2
        exponent = -math.log(self.max_period) * torch.arange(0, half_dim, dtype=torch.float32) / half_dim
        thetas = t * torch.exp(exponent)
        return torch.cat([torch.sin(thetas), torch.cos(thetas)], dim=0)

    def batched_sincos_encode(self, t: torch.Tensor) -> torch.Tensor:
        # t shape: (B,)
        B = t.shape[0]
        enc = [self.sincos_encode(int(v.item() * self.timestep_mult)) for v in t]
        return torch.stack(enc, dim=0)

    def training_pair(self, signal: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor):
        # timestep: integer tensor (B,)
        tw = timestep.view(-1).long()
        if self.predict == "velocity":
            s_w = self.signal_weight[tw].view(-1, 1, 1, 1).to(signal.device)
            n_w = self.noise_weight[tw].view(-1, 1, 1, 1).to(signal.device)
            x = s_w * signal + n_w * noise
            y = -n_w * signal + s_w * noise
            return x, y
        elif self.predict == "signal":
            s_w = self.signal_weight[tw].view(-1, 1, 1, 1).to(signal.device)
            n_w = self.noise_weight[tw].view(-1, 1, 1, 1).to(signal.device)
            x = s_w * signal + n_w * noise
            y = signal
            return x, y
        else:
            raise NotImplementedError(self.predict)

    def model_input(self, sample: torch.Tensor, input_cond: Optional[torch.Tensor], timestep: int):
        # returns embedding (1,D) and x merged sample
        enc = self.sincos_encode(int(timestep * self.timestep_mult))
        embedding = enc.unsqueeze(0)
        if self.condition == "direct":
            x = torch.cat([sample, input_cond], dim=1)
        elif self.condition == "none":
            x = sample
        else:
            raise NotImplementedError(self.condition)
        return embedding, x

    def loss(
        self,
        model_fn: Callable,  # model_fn(x, embedding) -> prediction
        input_cond: torch.Tensor,
        svbrdf: torch.Tensor,
        device: torch.device,
    ):
        """
        model_fn should be a callable that accepts (x, embedding, skip_additions=None, mid_additions=None)
        embedding is (B, embedding_dim)
        """
        B = svbrdf.shape[0]
        # sample random timesteps per sample in batch
        timesteps = torch.randint(0, self.num_train_steps, size=(B,), device=device)
        encoded_t = self.batched_sincos_encode(timesteps.float()).to(device)
        # draw noise
        noise = torch.randn_like(svbrdf, device=device)
        x, y = self.training_pair(svbrdf, noise, timesteps.to(device))
        embedding = encoded_t  # no extra text/clip in basic case

        # run model
        y_est = model_fn(x, embedding)

        l2 = (y_est - y) ** 2
        # ignore small errors < (1/255)^2 per JAX
        thr = (1.0 / 255.0) ** 2
        l2 = l2 * (l2 > thr).float()
        loss = l2.mean()
        return loss, {"diffusion": loss.item()}

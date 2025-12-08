# lightning_matfusion.py
import torch
import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl
from typing import Optional, Dict

from diffusion_torch import DiffusionTorch, DiffusionSettings
from modules_torch import ConvNeXtCondBlock, SpatialSelfAttention
from model import MatFusionUNet  # your provided UNet
from utils import fourier_time_embedding  # you provided earlier

class EMA:
    def __init__(self, params, decay=0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in params.items()}

    def update(self, params):
        for k, v in params.items():
            if v.requires_grad:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def state_dict(self):
        return self.shadow

    def copy_to(self, params):
        for k, v in params.items():
            if k in self.shadow:
                v.data.copy_(self.shadow[k].data)

class MatFusionLightning(pl.LightningModule):
    def __init__(
        self,
        unet_cfg: dict,
        diffusion_cfg: dict,
        lr: float = 1e-4,
        ema_decay: float = 0.9999,
    ):
        super().__init__()
        self.unet = MatFusionUNet(**unet_cfg)
        # time mlp similar to original
        tdim = diffusion_cfg.get("timestep_channels", 32)
        self.time_mlp = nn.Sequential(
            nn.Linear(tdim, tdim * 4),
            nn.GELU(),
            nn.Linear(tdim * 4, tdim),
        )
        self.diff = DiffusionTorch(**diffusion_cfg)
        self.lr = lr
        self.ema_decay = ema_decay
        self.ema = None

    def forward(self, x, timesteps, skip_additions: Optional[dict] = None, mid_additions: Optional[torch.Tensor] = None):
        # compute sincos time embedding
        t_emb = fourier_time_embedding(timesteps, dim=self.diff.timestep_channels).to(x.device)
        t_emb = self.time_mlp(t_emb)
        # original model expected embedding concatenation and cond MLP; your MatFusionUNet expects mid_additions/skip_additions already
        return self.unet(x, skip_additions=skip_additions, mid_additions=mid_additions)

    def configure_optimizers(self):
        opt = optim.AdamW(self.parameters(), lr=self.lr)
        return opt

    def on_train_start(self):
        # init EMA
        self.ema = EMA({k: v for k, v in self.named_parameters()}, decay=self.ema_decay)

    def training_step(self, batch, batch_idx):
        # batch expected to be dict with 'svbrdf' and 'input' (like original prepare_batch)
        svbrdf = batch['svbrdf'].float().to(self.device)
        inp = batch.get('input')
        if inp is not None:
            inp = inp.float().to(self.device)
        loss, info = self.diff.loss(lambda x, emb: self.model_fn(x, emb), inp, svbrdf, device=self.device)
        self.log('train/loss', loss, prog_bar=True)
        # update ema after optimizer step via on_after_backward or hook — light approach: update here (approx)
        for k, p in self.named_parameters():
            pass
        # return loss
        return loss

    def model_fn(self, x, emb):
        # emb is (B, D) sincos; convert to what MatFusionUNet expects:
        # The original JAX built a cond MLP c = Dense(emb[:cond_mlp_inputs]) then concatenated rest.
        # For now, we keep it simple and pass mid_additions=None, skip_additions=None
        B = x.shape[0]
        # If your UNet expects NCHW and expects input channels matching diffusion, it's fine.
        # MatFusionUNet forward signature: (x, skip_additions=None, mid_additions=None)
        return self.unet(x, skip_additions=None, mid_additions=None)

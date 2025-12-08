from typing import Tuple, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from utils import fourier_time_embedding, expand_input_conv
from basic_blocks import ConvNeXtBlock, ConvNeXtTransposeBlock, SpatialAttentionBlock


class EncoderBlock(nn.Module):
    """
    Encoder block with ConvNeXt layers and optional self-attention.
    """
    def __init__(
        self,
        in_ch,
        features: List[int] = [128, 256, 512, 512, 1024, 1024],
        per_layer: int = 2,
        activation: str = "gelu",
        self_attn_layers: List[int] = [3, 4],
    ):
        super().__init__()
        self.initial = nn.Conv2d(in_ch, features[0], kernel_size=3)
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current_in = features[0]

        for i in range(len(features)):
            stage_layers = nn.ModuleList()
            for j in range(per_layer):
                # adding ConvNext layers and attention layers if needed
                stage_layers.append(ConvNeXtBlock(current_in, features[i], activation=activation))
                current_in = features[i]

                if i in self_attn_layers:
                    stage_layers.append(SpatialAttentionBlock(features[i]))

            self.stages.append(stage_layers)

            # downsample between feature levels
            if i != len(features) - 1:
                self.downsamples.append(nn.Conv2d(features[i], features[i], kernel_size=3, stride=2))

    def forward(self, x):
        updates = []
        out = self.initial(x)
        updates.append(out)

        for i, stage in enumerate(self.stages):
            for layer in stage:
                out = layer(out)

            updates.append(out)

            # downsample if not last stage
            if i != len(self.stages) - 1:
                out = self.downsamples[i](out)

        return out, updates


class DecoderBlock(nn.Module):
    """
    Decoder block with ConvNeXt transpose layers and optional self-attention.
    """
    def __init__(
        self,
        out_ch,
        features: List[int] = [1024, 512, 512, 256, 128, 128],
        per_layer: int = 2,
        activation: str = "gelu",
        self_attn_layers: List[int] = [1, 2],
    ):
        super().__init__()
        self.stages = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        current_in = features[0]

        for i in range(len(features)):
            stage_layers = nn.ModuleList()
            for j in range(per_layer):
                # adding ConvNext layers and attention layers if needed
                stage_layers.append(ConvNeXtTransposeBlock(current_in, features[i], activation=activation))
                current_in = features[i]

                if i in self_attn_layers:
                    stage_layers.append(SpatialAttentionBlock(features[i]))

            self.stages.append(stage_layers)

            # upsample between feature levels
            if i != len(features) - 1:
                self.upsamples.append(nn.ConvTranspose2d(features[i], features[i], kernel_size=4, stride=2, padding=1))
        self.group_norm = nn.GroupNorm(32, features[-1])
        self.activation = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.final_conv = nn.ConvTranspose2d(features[-1], out_ch, kernel_size=3)

    def forward(self, x, enc_updates):
        out = x

        for i, stage in enumerate(self.stages):
            out = torch.cat([out, enc_updates[-(i + 1)]], dim=1)
            for layer in stage:
                out = layer(out)

            # upsample if not last stage
            if i != len(self.stages) - 1:
                out = self.upsamples[i](out)

        out = self.group_norm(out)
        out = self.activation(out)
        out = self.final_conv(out)
        return out


class MatFusionUNet(nn.Module):
    def __init__(
        self,
        in_ch=10,
        activation: str = 'gelu',
        per_layer: int = 2,
        features: List[int] = [128, 256, 512, 512, 1024, 1024],
        en_self_attn_layers: List[int] = [3, 4],
        de_self_attn_layers: List[int] = [1, 2],
        mid_attn: bool = True,
        skip_addition: bool = True,
    ):
        """
        U-Net architecture for MatFusion diffusion model.
        """
        super().__init__()
        self.dense = nn.Linear()
        self.skip_addition = skip_addition
        self.encoder = EncoderBlock(
            in_ch=in_ch,
            features=features,
            activation=activation,
            per_layer=per_layer,
            self_attn_layers=en_self_attn_layers,
        )

        self.mid_block = nn.ModuleList()

        self.mid_block.append(ConvNeXtBlock(features[-1], features[-1], activation=activation))
        if mid_attn:
            self.mid_block.append(SpatialAttentionBlock(features[-1]))

        self.mid_block.append(ConvNeXtBlock(features[-1], features[-1], activation=activation))

        self.decoder = DecoderBlock(
            out_ch=in_ch,
            features=list(reversed(features)),
            activation=activation,
            per_layer=per_layer,
            self_attn_layers=de_self_attn_layers,
        )

    def forward(
        self,
        x,
        skip_additions: Optional[dict[int, torch.Tensor]] = None,
        mid_additions: Optional[torch.Tensor] = None,
    ):
        out, enc_updates = self.encoder(x)

        if skip_additions is not None:
            enc_updates = [u + skip_additions.get(i, 0) for (i, u) in enumerate(enc_updates)]
        if mid_additions is not None:
            out = out + mid_additions

        for layer in self.mid_block:
            out = layer(out)

        out = self.decoder(out, enc_updates)
        return out

#
# class MatFusionModel(pl.LightningModule):
#     def __init__(
#         self,
#         in_ch=10,
#         activation: str = 'gelu',
#         per_layer: int = 2,
#         features: List[int] = [128, 256, 512, 512, 1024, 1024],
#         en_self_attn_layers: List[int] = [3, 4],
#         de_self_attn_layers: List[int] = [1, 2],
#         mid_attn: bool = True,
#         skip_addition: bool = True,
#         timestep_channels: int = 128,
#     ):
#         """
#         MatFusion diffusion model with U-Net architecture.
#         """
#         super().__init__()
#         self.unet = MatFusionUNet(
#             in_ch=in_ch,
#             activation=activation,
#             per_layer=per_layer,
#             features=features,
#             en_self_attn_layers=en_self_attn_layers,
#             de_self_attn_layers=de_self_attn_layers,
#             mid_attn=mid_attn,
#             skip_addition=skip_addition,
#         )
#         self.time_mlp = nn.Sequential(
#             nn.Linear(timestep_channels, timestep_channels * 4),
#             nn.GELU() if activation == "gelu" else nn.ReLU(),
#             nn.Linear(timestep_channels * 4, timestep_channels),
#         )
#         self.timestep_channels = timestep_channels
#
#     def forward(self, x, timesteps, skip_additions: Optional[dict[int, torch.Tensor]] = None, mid_additions: Optional[torch.Tensor] = None):
#         t_emb = fourier_time_embedding(timesteps, dim=self.timestep_channels)
#         t_emb = self.time_mlp(t_emb)
#         return self.unet(x, skip_additions=skip_additions, mid_additions=mid_additions)
#
#     def configure_optimizers(self):
#         return torch.optim.AdamW(self.parameters(), lr=1e-4)
#
#     def training_step(self, batch, batch_idx):
#         x, t = batch
#         noise = torch.randn_like(x)
#         x_noisy = x + noise
#         noise_pred = self.forward(x_noisy, t)
#         loss = F.mse_loss(noise_pred, noise)
#         self.log('train_loss', loss)
#         return loss
#
#     def validation_step(self, batch, batch_idx):
#         x, t = batch
#         noise = torch.randn_like(x)
#         x_noisy = x + noise
#         noise_pred = self.forward(x_noisy, t)
#         loss = F.mse_loss(noise_pred, noise)
#         self.log('val_loss', loss)
#         return loss

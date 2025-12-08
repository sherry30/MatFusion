from lightning_matfusion import MatFusionLightning
unet_cfg = {
    "in_ch": 10,
    "activation": "gelu",
    "per_layer": 2,
    "features": [128, 256, 512, 512, 1024, 1024],
    "en_self_attn_layers": [3,4],
    "de_self_attn_layers": [1,2],
    "mid_attn": True,
    "skip_addition": True,
}
diff_cfg = {
    "timestep_channels": 32,
    "num_train_steps": 1000,
    "predict": "velocity",
    "condition": "none",
}
model = MatFusionLightning(unet_cfg=unet_cfg, diffusion_cfg=diff_cfg)
trainer = pl.Trainer(gpus=1, max_epochs=10)
trainer.fit(model, train_dataloader)

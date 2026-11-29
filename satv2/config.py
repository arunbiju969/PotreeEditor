"""SegmentAnyTreeV2 configuration — values from the paper (Table A.5 / Sec 3).

Wielgosz, Puliti, Astrup (NIBIO), "SegmentAnyTreeV2", arXiv:2606.08206v2.
"""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Satv2Config:
    # --- preprocessing (Table A.5) ---
    voxel_size: float = 0.20
    cylinder_radius: float = 16.0
    max_points_per_crop: int = 650_000
    in_channels: int = 3            # centered XYZ (paper: PTv3 learns from XYZ)

    # --- PTv3 backbone (Table A.5) ---
    enc_depths: Tuple[int, ...] = (3, 3, 3, 12, 3)
    enc_channels: Tuple[int, ...] = (48, 96, 192, 384, 192)
    enc_num_head: Tuple[int, ...] = (4, 8, 16, 32, 16)
    dec_depths: Tuple[int, ...] = (2, 2, 2, 2)
    dec_channels: Tuple[int, ...] = (384, 256, 128, 128)
    dec_num_head: Tuple[int, ...] = (32, 16, 8, 8)
    patch_size: int = 1024
    output_dim: int = 128           # backbone per-voxel feature F ∈ V×128
    drop_path: float = 0.30
    order: Tuple[str, ...] = ("z", "z-trans", "hilbert", "hilbert-trans")

    # --- semantic head (3 classes: ground=0, wood=1, leaf=2) ---
    num_sem_cls: int = 3
    sem_hidden: int = 128
    sem_class_weights: Tuple[float, ...] = (1.0, 10.0, 2.0)

    # --- ISA / embedding (Sec 3.5) ---
    embed_dim: int = 5
    num_queries: int = 400
    isa_warmup_epochs: int = 30
    disc_var_margin: float = 0.5
    disc_dist_margin: float = 2.5

    # --- instance decoder (Sec 3.6, Table A.5) ---
    decoder_dim: int = 128
    decoder_layers: int = 6
    decoder_heads: int = 4
    decoder_ffn_mult: int = 4
    mask_threshold: float = 0.5

    # --- optimization (Sec 3.8) ---
    lr_backbone: float = 3e-4
    lr_other: float = 3e-3
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    epochs: int = 1000

    # --- loss weights (Sec 3.7) ---
    lambda_dice: float = 2.0
    lambda_focal: float = 2.0
    lambda_score: float = 0.5
    lambda_cls: float = 0.0
    lambda_disc: float = 1.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0

    def backbone_kwargs(self):
        ps = (self.patch_size,) * len(self.enc_channels)
        dps = (self.patch_size,) * len(self.dec_channels)
        return dict(
            in_channels=self.in_channels, order=self.order,
            stride=(2, 2, 2, 2),
            enc_depths=self.enc_depths, enc_channels=self.enc_channels,
            enc_num_head=self.enc_num_head, enc_patch_size=ps,
            dec_depths=self.dec_depths, dec_channels=self.dec_channels,
            dec_num_head=self.dec_num_head, dec_patch_size=dps,
            drop_path=self.drop_path,
            enable_flash=False, enable_rpe=False,
            upcast_attention=True, upcast_softmax=True,
        )
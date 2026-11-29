"""SegmentAnyTreeV2 — full model assembly (paper Sec 3).

PTv3 backbone -> per-voxel feature F (V x 128)
  -> semantic head (decoupled, 3 classes)
  -> embedding head (5-D discriminative)
  -> ISA query init (FPS in embedding space, Q=400)
  -> tree-focused cross-attention instance decoder (masks + scores)
"""
import torch
import torch.nn as nn

from .backbone.ptv3 import PointTransformerV3
from .config import Satv2Config
from .heads import SemanticHead, EmbeddingHead, ISAQueryInit
from .decoder import InstanceDecoder


class SegmentAnyTreeV2(nn.Module):
    def __init__(self, cfg: Satv2Config = None):
        super().__init__()
        self.cfg = cfg or Satv2Config()
        c = self.cfg
        self.backbone = PointTransformerV3(**c.backbone_kwargs())
        # backbone final decoder channels -> paper's 128-d per-voxel feature F
        self.proj = nn.Linear(c.dec_channels[0], c.output_dim)
        self.semantic_head = SemanticHead(c.output_dim, c.sem_hidden, c.num_sem_cls)
        self.embedding_head = EmbeddingHead(c.output_dim, c.output_dim, c.embed_dim)
        self.isa = ISAQueryInit(c.num_queries)
        self.decoder = InstanceDecoder(
            c.decoder_dim, c.decoder_layers, c.decoder_heads,
            c.decoder_ffn_mult, c.mask_threshold,
        )

    def forward(self, data_dict, use_isa=True, gt_tree_mask=None):
        point = self.backbone(data_dict)
        F = self.proj(point.feat)                       # (V, 128)
        sem_logits = self.semantic_head(F)              # (V, 3)
        embedding = self.embedding_head(F)              # (V, 5)

        if gt_tree_mask is not None:
            tree_mask = gt_tree_mask.bool()
        else:
            sem_pred = sem_logits.argmax(dim=1)
            tree_mask = (sem_pred == 1) | (sem_pred == 2)   # wood / leaf

        queries, seed_idx = self.isa(F, embedding, tree_mask, use_isa=use_isa)
        dec = self.decoder(F, tree_mask, queries)

        return dict(
            feat=F, sem_logits=sem_logits, embedding=embedding,
            tree_mask=tree_mask, queries=queries, seed_idx=seed_idx,
            mask_logits=dec["mask_logits"], scores=dec["scores"],
            grid_coord=point.grid_coord, coord=point.coord,
        )
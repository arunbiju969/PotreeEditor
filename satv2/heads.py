"""SaTv2 prediction heads and Instance-Seed-Attention (ISA) query initialisation.

Paper Sec 3.4-3.5:
  - Semantic head: lightweight per-voxel MLP on backbone features (decoupled
    from the instance decoder).
  - Embedding head: E = Linear128->5( ReLU( Linear128->128(F) ) )  (Eq 6),
    trained with a discriminative loss so same-instance voxels cluster.
  - ISA: Q=400 seeds via farthest-point sampling in the 5-D embedding space
    among tree voxels; each seed contributes its backbone feature F[i*] as the
    initial instance query.
"""
import torch
import torch.nn as nn
from torch_cluster import fps


class SemanticHead(nn.Module):
    def __init__(self, dim=128, hidden=128, num_cls=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, num_cls),
        )

    def forward(self, feat):           # feat: (V, dim)
        return self.net(feat)          # (V, num_cls) logits


class EmbeddingHead(nn.Module):
    def __init__(self, dim=128, hidden=128, embed_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, feat):           # (V, dim) -> (V, embed_dim)
        return self.net(feat)


class ISAQueryInit(nn.Module):
    """Instance-aware query initialisation by FPS in embedding space."""

    def __init__(self, num_queries=400):
        super().__init__()
        self.num_queries = num_queries
        # learned fallback queries used before the ISA warm-up epoch
        self.learned_queries = nn.Parameter(torch.randn(num_queries, 128) * 0.02)

    def forward(self, feat, embedding, tree_mask, use_isa=True):
        """feat: (V,128); embedding: (V,5); tree_mask: (V,) bool.

        Returns (queries (Q,128), seed_global_idx (Q,) long or None).
        Before warm-up (use_isa=False) returns learned embeddings.
        """
        Q = self.num_queries
        tree_idx = torch.nonzero(tree_mask, as_tuple=False).squeeze(1)
        if not use_isa or tree_idx.numel() == 0:
            return self.learned_queries, None

        emb_tree = embedding[tree_idx]                 # (T, 5)
        T = emb_tree.shape[0]
        batch = torch.zeros(T, dtype=torch.long, device=feat.device)
        ratio = min(1.0, Q / max(1, T))
        seed_local = fps(emb_tree, batch, ratio=ratio)   # indices into tree pool
        # fps may return slightly fewer/more than Q; pad/truncate to Q
        if seed_local.numel() >= Q:
            seed_local = seed_local[:Q]
            seed_global = tree_idx[seed_local]
        else:
            pad = Q - seed_local.numel()
            extra = torch.randint(0, T, (pad,), device=feat.device)
            seed_local = torch.cat([seed_local, extra])
            seed_global = tree_idx[seed_local]
        queries = feat[seed_global]                    # (Q, 128)
        return queries, seed_global
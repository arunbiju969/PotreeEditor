"""SaTv2 tree-focused cross-attention instance decoder (paper Sec 3.6).

Novelty vs ForestFormer3D:
  * semantic prediction is OUTSIDE this decoder (lightweight head); the decoder
    only groups tree instances.
  * tree-point filtering: attention/scoring memory restricted to tree voxels
    (wood/leaf), shrinking the quadratic attention cost (Eq 7).
  * asymmetric dual memory banks: separate projections for attention memory
    and mask-scoring memory.
  * iterative attention masking (Mask2Former-style, Eq 11): each query attends
    only to its current predicted foreground.
  * dedicated score head regressing mask quality (soft IoU) for confidence
    ranking / NMS in the global merge.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    def __init__(self, dim=128, heads=4):
        super().__init__()
        assert dim % heads == 0
        self.h = heads
        self.dh = dim // heads
        self.scale = self.dh ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, query, memory, attn_mask=None):
        # query (Q,d), memory (T,d), attn_mask (Q,T) bool: True => suppress
        Q, T = query.shape[0], memory.shape[0]
        q = self.q(query).view(Q, self.h, self.dh).transpose(0, 1)   # (h,Q,dh)
        k = self.k(memory).view(T, self.h, self.dh).transpose(0, 1)  # (h,T,dh)
        v = self.v(memory).view(T, self.h, self.dh).transpose(0, 1)
        attn = (q @ k.transpose(-2, -1)) * self.scale                # (h,Q,T)
        if attn_mask is not None:
            attn = attn.masked_fill(attn_mask.unsqueeze(0), float("-inf"))
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(0, 1).reshape(Q, -1)              # (Q,d)
        return self.o(out)


class SelfAttention(nn.Module):
    def __init__(self, dim=128, heads=4):
        super().__init__()
        self.mha = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, q):
        out, _ = self.mha(q, q, q, need_weights=False)
        return out


class DecoderLayer(nn.Module):
    def __init__(self, dim=128, heads=4, ffn_mult=4):
        super().__init__()
        self.cross = CrossAttention(dim, heads)
        self.self_attn = SelfAttention(dim, heads)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult), nn.ReLU(inplace=True),
            nn.Linear(dim * ffn_mult, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, q, memory, attn_mask):
        q = self.norm1(q + self.cross(q, memory, attn_mask))   # Eq 8
        q = self.norm2(q + self.self_attn(q))                  # Eq 9
        q = self.norm3(q + self.ffn(q))                        # Eq 10
        return q


class MaskHead(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, q, mask_memory):
        # q (Q,d), mask_memory (T,d) -> logits (Q,T)
        qt = self.norm(q)
        return self.proj(qt) @ mask_memory.transpose(0, 1)     # Eq 13


class ScoreHead(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, 1)

    def forward(self, q):
        qt = self.norm(q)
        return self.fc2(F.relu(self.fc1(qt))).squeeze(-1)      # Eq 14 (Q,)


class InstanceDecoder(nn.Module):
    def __init__(self, dim=128, layers=6, heads=4, ffn_mult=4, mask_thr=0.5):
        super().__init__()
        self.dim = dim
        self.mask_thr = mask_thr
        # asymmetric dual memory projections (separate weights)
        self.attn_proj = nn.Linear(dim, dim)
        self.mask_proj = nn.Linear(dim, dim)
        self.layers = nn.ModuleList(
            [DecoderLayer(dim, heads, ffn_mult) for _ in range(layers)]
        )
        self.mask_head = MaskHead(dim)
        self.score_head = ScoreHead(dim)

    def forward(self, feat, tree_mask, queries):
        """feat (V,d), tree_mask (V,) bool, queries (Q,d).

        Returns dict with:
          mask_logits (Q,V)  full-voxel logits (non-tree = -100)
          scores      (Q,)   raw objectness logits
          tree_mask   (V,)   the tree voxel mask used
        """
        V = feat.shape[0]
        tree_idx = torch.nonzero(tree_mask, as_tuple=False).squeeze(1)
        T = tree_idx.numel()
        if T == 0:
            return dict(
                mask_logits=torch.full((queries.shape[0], V), -100.0, device=feat.device),
                scores=self.score_head(queries), tree_mask=tree_mask,
            )

        M_attn = self.attn_proj(feat)[tree_idx]    # (T,d)  Eq 7
        M_mask = self.mask_proj(feat)[tree_idx]    # (T,d)

        q = queries
        # initial mask A0 from projecting queries through the mask head (Sec 3.6.2)
        m_hat = self.mask_head(q, M_mask)          # (Q,T)
        A = torch.sigmoid(m_hat) < self.mask_thr   # True => suppress

        for layer in self.layers:
            # safety: clear fully-masked rows to avoid degenerate softmax
            all_masked = A.all(dim=1)
            if all_masked.any():
                A[all_masked] = False
            q = layer(q, M_attn, A)
            m_hat = self.mask_head(q, M_mask)
            A = torch.sigmoid(m_hat) < self.mask_thr

        # scatter tree logits back to full voxel set; non-tree = -100 (Eq 13)
        full_logits = torch.full((q.shape[0], V), -100.0, device=feat.device)
        full_logits[:, tree_idx] = m_hat
        scores = self.score_head(q)
        return dict(mask_logits=full_logits, scores=scores, tree_mask=tree_mask)
"""Overfit a tiny synthetic forest scene to prove SaTv2 trains end-to-end.

Scene: a ground plane + 5 well-separated trees (trunk=wood, crown=leaf), each
with a known instance ID. We train the small-config model and check that
(1) the loss falls and (2) the predicted instances recover the 5 GT trees.
This validates the implementation, NOT paper-level accuracy (no real data).
"""
import os
import sys, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from satv2 import Satv2Config, SegmentAnyTreeV2
from satv2.losses import total_loss

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1); np.random.seed(1)


def make_scene():
    pts, sem, inst = [], [], []
    # ground plane
    g = np.random.rand(1200, 3) * [20, 20, 0.2]
    pts.append(g); sem += [0]*len(g); inst += [0]*len(g)
    centers = [(4,4),(15,4),(4,15),(15,15),(10,10)]
    for k,(cx,cy) in enumerate(centers, start=1):
        h = np.random.uniform(4,7)
        # trunk (wood=1)
        t = np.random.rand(180,3)*[0.4,0.4,h*0.6] + [cx-0.2,cy-0.2,0]
        pts.append(t); sem += [1]*len(t); inst += [k]*len(t)
        # crown (leaf=2): blob near top
        c = np.random.randn(320,3)*[1.0,1.0,0.8] + [cx,cy,h*0.75]
        pts.append(c); sem += [2]*len(c); inst += [k]*len(c)
    P = np.concatenate(pts).astype(np.float32)
    S = np.array(sem, dtype=np.int64); I = np.array(inst, dtype=np.int64)
    return P, S, I


P, S, I = make_scene()
N = len(P)
coord = torch.from_numpy(P).to(dev)
gt_sem = torch.from_numpy(S).to(dev)
gt_inst = torch.from_numpy(I).to(dev)
data = dict(coord=coord, feat=coord.clone(), grid_size=0.2,
            batch=torch.zeros(N, dtype=torch.long, device=dev))
print(f"scene: {N} points, 5 trees, ground {int((S==0).sum())} pts")

cfg = Satv2Config(enc_depths=(1,1,1,2,1), enc_channels=(24,48,96,192,96),
                  enc_num_head=(2,4,8,16,8), dec_depths=(1,1,1,1),
                  dec_channels=(48,96,192,96), dec_num_head=(4,8,16,8),
                  num_queries=64, decoder_layers=3, drop_path=0.0)
m = SegmentAnyTreeV2(cfg).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)

m.train()
first = last = None
for step in range(1, 201):
    opt.zero_grad()
    out = m(data, use_isa=True, gt_tree_mask=(gt_sem>0))
    losses = total_loss(out, gt_sem, gt_inst, cfg, use_instance=True)
    losses["total"].backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    if step == 1: first = float(losses["total"])
    if step % 40 == 0:
        last = float(losses["total"])
        print(f"  step {step:3d}  total {last:7.3f}  sem {float(losses['sem']):.3f}"
              f"  inst {float(losses['inst']):.3f}  disc {float(losses['disc']):.3f}")
print(f"loss: {first:.3f} -> {last:.3f}  ({100*(1-last/first):.0f}% reduction)")

# ---- evaluate instance recovery ----
m.eval()
with torch.no_grad():
    out = m(data, use_isa=True)
    prob = torch.sigmoid(out["mask_logits"])      # (Q,V)
    scores = torch.sigmoid(out["scores"])         # (Q,)
    masks = prob > 0.5
    # greedy confidence-ordered acceptance (paper's global merge, simplified)
    order = torch.argsort(scores, descending=True)
    accepted, claimed = [], torch.zeros(N, dtype=torch.bool, device=dev)
    for q in order.tolist():
        if scores[q] < 0.5: continue
        mk = masks[q]
        if mk.sum() < 20: continue
        overlap = (mk & claimed).sum().float() / mk.sum().clamp(min=1)
        if overlap > 0.15: continue
        accepted.append(mk); claimed |= mk
    # match accepted masks to GT trees by IoU
    recovered = 0
    for k in range(1,6):
        gt = (gt_inst == k)
        best = 0.0
        for mk in accepted:
            inter = (mk & gt).sum().float()
            union = (mk | gt).sum().float()
            best = max(best, float(inter/union.clamp(min=1)))
        if best >= 0.5: recovered += 1
    print(f"accepted instances: {len(accepted)}; GT trees recovered (IoU>=0.5): {recovered}/5")
    sem_acc = (out["sem_logits"].argmax(1) == gt_sem).float().mean()
    print(f"semantic accuracy: {float(sem_acc)*100:.1f}%")
print("OVERFIT TEST DONE")
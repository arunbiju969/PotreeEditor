"""SaTv2 cylinder-level inference wrapper.

Runs the model on a point crop and returns per-point semantic labels, instance
IDs (via the paper's greedy confidence-ordered merge), and scores. This is the
output that feeds the existing ForestFormer3D-style canvas/merge pipeline.

NOTE: a freshly initialised model has random weights — this confirms the
pipeline runs at real tile scale; meaningful segmentation requires training on
labelled forest data (e.g. FOR-instance v2).
"""
import numpy as np
import torch


def grid_sample(xyz, voxel=0.2, max_points=200_000):
    """Voxel-grid subsample (mean point per voxel), cap total points."""
    grid = np.floor(xyz / voxel).astype(np.int64)
    _, inv, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    K = len(counts)
    sums = np.zeros((K, 3))
    np.add.at(sums, inv, xyz)
    centers = sums / counts[:, None]
    if K > max_points:
        sel = np.random.default_rng(0).choice(K, max_points, replace=False)
        centers = centers[sel]
    return centers.astype(np.float32)


@torch.no_grad()
def segment_points(model, xyz, cfg, device="cuda", voxel=0.2, max_points=200_000,
                   score_thr=0.5, mask_thr=0.5, overlap_thr=0.15, min_size=20):
    pts = grid_sample(np.asarray(xyz, dtype=np.float64), voxel, max_points)
    N = len(pts)
    coord = torch.from_numpy(pts).to(device)
    data = dict(coord=coord, feat=coord.clone(), grid_size=voxel,
                batch=torch.zeros(N, dtype=torch.long, device=device))
    model.eval()
    out = model(data, use_isa=True)
    sem = out["sem_logits"].argmax(1)                 # (N,)
    prob = torch.sigmoid(out["mask_logits"])          # (Q,N)
    scores = torch.sigmoid(out["scores"])             # (Q,)
    masks = prob > mask_thr

    # greedy confidence-ordered global merge (paper Sec 3.9, simplified)
    order = torch.argsort(scores, descending=True)
    inst = torch.zeros(N, dtype=torch.long, device=device)
    claimed = torch.zeros(N, dtype=torch.bool, device=device)
    next_id = 1
    n_acc = 0
    for q in order.tolist():
        if scores[q] < score_thr:
            continue
        mk = masks[q]
        if int(mk.sum()) < min_size:
            continue
        ov = (mk & claimed).sum().float() / mk.sum().clamp(min=1)
        if ov > overlap_thr:
            continue
        inst[mk] = next_id
        claimed |= mk
        next_id += 1
        n_acc += 1
    inst[sem == 0] = 0                                # ground -> instance 0
    return dict(
        points=pts, semantic=sem.cpu().numpy(),
        instance=inst.cpu().numpy(), n_instances=n_acc,
        scores=scores.cpu().numpy(),
    )


def run_on_las(model, las_path, cfg, device="cuda", **kw):
    import laspy
    with laspy.open(las_path) as r:
        pts = r.read()
    xyz = np.vstack([pts.x, pts.y, pts.z]).T
    return segment_points(model, xyz, cfg, device=device, **kw)
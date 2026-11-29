"""SaTv2 training objective (paper Sec 3.7, Eqs 15-27).

L = Lsem + w_inst * Linst * [epoch >= tau_ISA] + lambda_disc * Ldisc
  Lsem  = 0.5 * weighted CE + 0.5 * Lovasz-Softmax
  Linst = 2*dice + 2*focal + 0.5*score (+ 0*cls)   [one-to-many ISA matching]
  Ldisc = Lvar + Ldist + 1e-3 * Lreg
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- Lovasz-Softmax
def _lovasz_grad(gt_sorted):
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax(probs, labels, classes="present", ignore_index=255):
    """probs (N,C) softmax probabilities; labels (N,) long."""
    C = probs.shape[1]
    losses = []
    for c in range(C):
        fg = (labels == c).float()
        if classes == "present" and fg.sum() == 0:
            continue
        errors = (fg - probs[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        perm = perm.detach()
        fg_sorted = fg[perm]
        grad = _lovasz_grad(fg_sorted)
        losses.append(torch.dot(errors_sorted, grad))
    if not losses:
        return probs.sum() * 0.0
    return torch.stack(losses).mean()


def semantic_loss(logits, gt_sem, class_weights):
    w = torch.tensor(class_weights, device=logits.device, dtype=logits.dtype)
    ce = F.cross_entropy(logits, gt_sem, weight=w)
    probs = F.softmax(logits, dim=1)
    lov = lovasz_softmax(probs, gt_sem)
    return 0.5 * ce + 0.5 * lov


# ---------------------------------------------------------------- discriminative
def discriminative_loss(embedding, gt_instance, var_margin=0.5, dist_margin=2.5,
                        reg_weight=1e-3):
    """De Brabandere et al. discriminative loss on tree voxels.
    embedding (T,5); gt_instance (T,) with -1/0 = non-instance (ignored)."""
    valid = gt_instance > 0
    emb = embedding[valid]
    inst = gt_instance[valid]
    if inst.numel() == 0:
        return embedding.sum() * 0.0
    uniq, inv = torch.unique(inst, return_inverse=True)
    K = uniq.numel()
    # cluster means
    means = torch.zeros(K, emb.shape[1], device=emb.device)
    counts = torch.zeros(K, device=emb.device)
    means.index_add_(0, inv, emb)
    counts.index_add_(0, inv, torch.ones_like(inv, dtype=emb.dtype))
    means = means / counts.clamp(min=1).unsqueeze(1)
    # variance: pull points to their cluster mean within margin
    d = (emb - means[inv]).norm(dim=1)
    l_var = torch.clamp(d - var_margin, min=0).pow(2).mean()
    # distance: push cluster centres apart beyond dist_margin
    if K > 1:
        diff = means.unsqueeze(0) - means.unsqueeze(1)          # (K,K,5)
        dist = diff.norm(dim=2)
        mask = 1 - torch.eye(K, device=emb.device)
        l_dist = torch.clamp(2 * dist_margin - dist, min=0).pow(2)
        l_dist = (l_dist * mask).sum() / (mask.sum() + 1e-8)
    else:
        l_dist = emb.sum() * 0.0
    l_reg = means.norm(dim=1).mean()
    return l_var + l_dist + reg_weight * l_reg


# ---------------------------------------------------------------- instance
def _dice_loss(prob, target):
    # prob/target (Q,T)
    num = 2 * (prob * target).sum(1) + 1
    den = prob.sum(1) + target.sum(1) + 1
    return (1 - num / den).mean()


def _focal_loss(prob, target, alpha=0.25, gamma=2.0):
    pt = torch.where(target == 1, prob, 1 - prob)
    at = torch.where(target == 1, alpha, 1 - alpha)
    loss = -at * (1 - pt).pow(gamma) * pt.clamp(min=1e-8).log()
    return loss.mean()


def instance_loss(mask_logits, scores, seed_idx, gt_instance, gt_sem, cfg):
    """One-to-many ISA matching (Sec 3.7.2). Each query is supervised against
    the GT instance of its seed voxel; queries whose seed has no valid instance
    get a zero target. mask_logits (Q,V); scores (Q,)."""
    device = mask_logits.device
    Q, V = mask_logits.shape
    tree = (gt_sem == 1) | (gt_sem == 2)
    tree_idx = torch.nonzero(tree, as_tuple=False).squeeze(1)
    T = tree_idx.numel()
    if T == 0 or seed_idx is None:
        return mask_logits.sum() * 0.0, scores.sum() * 0.0

    ml = mask_logits[:, tree_idx]                       # (Q,T)
    prob = torch.sigmoid(ml)
    gt_inst_tree = gt_instance[tree_idx]                # (T,)

    # build target masks from each query's seed instance
    if seed_idx is None:
        seed_inst = torch.zeros(Q, dtype=torch.long, device=device)
    else:
        seed_inst = gt_instance[seed_idx]               # (Q,)
    # GT instance masks on tree voxels: (K,T)
    uniq = torch.unique(gt_inst_tree[gt_inst_tree > 0])
    target = torch.zeros(Q, T, device=device)
    valid_q = seed_inst > 0
    if uniq.numel() > 0 and valid_q.any():
        # map each unique instance to its mask
        inst_to_row = {int(u): i for i, u in enumerate(uniq.tolist())}
        gt_masks = torch.zeros(uniq.numel(), T, device=device)
        for i, u in enumerate(uniq.tolist()):
            gt_masks[i] = (gt_inst_tree == u).float()
        rows = torch.tensor([inst_to_row.get(int(s), -1) for s in seed_inst.tolist()],
                            device=device)
        has = rows >= 0
        target[has] = gt_masks[rows[has]]

    l_dice = _dice_loss(prob, target)
    l_focal = _focal_loss(prob, target, cfg.focal_alpha, cfg.focal_gamma)

    # score target: max soft IoU over GT instances (Eq 21), detached
    with torch.no_grad():
        if uniq.numel() > 0:
            inter = prob @ gt_masks.t()                 # (Q,K)
            psum = prob.sum(1, keepdim=True)
            gsum = gt_masks.sum(1).unsqueeze(0)
            soft_iou = inter / (psum + gsum - inter + 1e-6)
            s_target = soft_iou.max(dim=1).values
        else:
            s_target = torch.zeros(Q, device=device)
    l_score = F.mse_loss(torch.sigmoid(scores), s_target)

    l_inst = (cfg.lambda_dice * l_dice + cfg.lambda_focal * l_focal
              + cfg.lambda_score * l_score)
    return l_inst, l_score


def total_loss(out, gt_sem, gt_instance, cfg, use_instance=True):
    l_sem = semantic_loss(out["sem_logits"], gt_sem, cfg.sem_class_weights)
    l_disc = discriminative_loss(out["embedding"], gt_instance,
                                 cfg.disc_var_margin, cfg.disc_dist_margin)
    if use_instance:
        l_inst, _ = instance_loss(out["mask_logits"], out["scores"],
                                  out["seed_idx"], gt_instance, gt_sem, cfg)
    else:
        l_inst = out["mask_logits"].sum() * 0.0
    total = l_sem + cfg.lambda_disc * l_disc + l_inst
    return dict(total=total, sem=l_sem, disc=l_disc, inst=l_inst)
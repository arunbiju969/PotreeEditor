"""Minimal stand-ins for the few Pointcept/timm/addict dependencies the official
PTv3 source imports, so the backbone runs with only torch + spconv + torch_scatter
(all already present in the ff3d env). No new packages required.
"""
import torch
import torch.nn as nn


class Dict(dict):
    """addict.Dict replacement: a dict with attribute access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name)


def drop_path(x, drop_prob: float = 0.0, training: bool = False, scale_by_keep: bool = True):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """timm.layers.DropPath replacement (stochastic depth per sample)."""

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)


class PDNorm(nn.Module):
    """Prompt-decoupled norm stub. SaTv2 does not use prompt training
    (pdnorm_bn/pdnorm_ln stay False), so this is never instantiated; it exists
    only to satisfy the import in the vendored PTv3 source."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError("PDNorm (prompt training) is not used by SaTv2")
"""ImageNet-pretrained timm backbone with a TSN-style stem for non-RGB inputs."""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights come from the local HF cache (no network on 18 Oct)

import timm
import torch
import torch.nn as nn


class AttnHead(nn.Module):
    """Attention pooling: each feature-map cell predicts the outputs and a weight; softmax-weighted sum.
    Lets the network down-weight BEV regions covered by vehicles instead of averaging them in."""

    def __init__(self, c, n_out, drop):
        super().__init__()
        self.norm = nn.GroupNorm(1, c)
        self.drop = nn.Dropout(drop)
        self.val = nn.Conv2d(c, n_out, 1)
        self.att = nn.Conv2d(c, 1, 1)

    def forward(self, f):
        f = self.norm(f)
        w = self.att(f).flatten(2).softmax(-1)                     # (B, 1, h*w)
        v = self.val(self.drop(f)).flatten(2)
        return (v * w).sum(-1)


def build_model(backbone, in_chans, n_out, drop=0.2, pool="avg"):
    m = timm.create_model(backbone, pretrained=True, num_classes=n_out, drop_rate=drop)
    name = m.pretrained_cfg["first_conv"]
    old = m.get_submodule(name)
    new = nn.Conv2d(in_chans, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        # TSN cross-modality init: mean RGB filter replicated; scaled so a constant input gives the same response
        new.weight.copy_(old.weight.mean(1, keepdim=True).repeat(1, in_chans, 1, 1) * 3 / in_chans)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    parent, _, attr = name.rpartition(".")
    setattr(m.get_submodule(parent) if parent else m, attr, new)
    if pool == "attn":
        m.attn_head = AttnHead(m.num_features, n_out, drop)
    return m


def forward(model, x):
    """Backbone in bf16, head in fp32: a bf16 output layer quantises speed to ~0.16 m/s steps."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f = model.forward_features(x.contiguous(memory_format=torch.channels_last))
    with torch.autocast("cuda", enabled=False):
        if hasattr(model, "attn_head"):
            return model.attn_head(f.float())
        return model.forward_head(f.float())

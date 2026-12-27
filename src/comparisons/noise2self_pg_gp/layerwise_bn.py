"""Population BN for a sequential DnCNN body. No optimization or disk writes."""
import copy
import torch
from torch import nn


@torch.no_grad()
def calibrate(model, inputs, batch_size, progress=None):
    """Return a separate eval model and FP64 pre-rounding moment records.

    inputs is a fixed NCHW tensor of realized model inputs (not targets).
    Every prefix sees the exact same tensor in eval mode. A mini-batch is
    only a memory partition. No samples or final partial batch are dropped.
    """
    if inputs.ndim != 4 or not len(inputs) or batch_size < 1:
        raise ValueError("Expected nonempty NCHW inputs and positive batch_size")
    m = copy.deepcopy(model).eval().requires_grad_(False)
    if not isinstance(m.body, nn.Sequential):
        raise TypeError("Expected a sequential DnCNN body")
    layers = list(m.body)
    if not all(isinstance(l, (nn.Conv2d, nn.ReLU, nn.BatchNorm2d)) for l in layers):
        raise TypeError("Unsupported layer in prefix")
    if not isinstance(layers[0], nn.Conv2d):
        raise TypeError("Expected a convolution first")
    p = next(m.parameters())
    if p.dtype not in (torch.float32, torch.float64):
        raise TypeError("Use FP32 or FP64 weights")
    records = []
    with torch.autocast(device_type=p.device.type, enabled=False):
        for pos, bn in enumerate(layers):
            if not isinstance(bn, nn.BatchNorm2d):
                continue
            if not bn.track_running_stats:
                raise ValueError("BatchNorm needs running statistics")
            parts = []
            count = None
            for x in inputs.split(batch_size):
                h = x.to(device=p.device, dtype=p.dtype)
                for layer in layers[:pos]:
                    h = layer(h)
                # Keep one FP64 record per image. Merge in the same order for
                # all partitions. Equal H,W imply equal pixel counts per image.
                count = h.shape[-2] * h.shape[-1]
                v, u = torch.var_mean(h.double(), dim=(2, 3), correction=0)
                parts.append(torch.stack((u, v), dim=0))
                del h
            us, vs = torch.cat(parts, dim=1).unbind(0)
            mu = us.mean(dim=0)
            var = (vs + (us - mu).square()).mean(dim=0)
            if not (torch.isfinite(mu).all() and torch.isfinite(var).all()):
                raise FloatingPointError(f"Non-finite BN input at body.{pos}")
            bn.running_mean.copy_(mu)
            bn.running_var.copy_(var)
            if not (torch.isfinite(bn.running_mean).all() and torch.isfinite(bn.running_var).all()):
                raise FloatingPointError(f"Unrepresentable statistics at body.{pos}")
            records.append(dict(pos=pos, n=len(inputs)*count,
                                mean=mu.tolist(), var=var.tolist()))
            if progress is not None:
                progress(len(records), records[-1])
    if not records:
        raise ValueError("No BatchNorm2d found")
    return m, records

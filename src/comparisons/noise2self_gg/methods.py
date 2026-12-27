"""Noise2Self masking and Neighbor2Neighbor sampling and losses."""
import torch
from torch.nn import functional as F

METHODS = ("noise2self", "neighbor2neighbor")


def n2s_input(y, gen, groups=None, phase=0):
    # A random 25-colouring. A single colour is marginally a 1/25 mask.
    b, _, h, w = y.shape
    if groups is None:
        groups = torch.randint(25, (b, 1, h, w), generator=gen, device=y.device)
    mask = groups == phase
    u = torch.rand(y.shape, generator=gen, device=y.device, dtype=y.dtype)
    return torch.where(mask, u, y), mask


def masked_mse(out, y, mask):
    if mask.shape != (y.shape[0], 1, *y.shape[2:]):
        raise ValueError("Expected one shared RGB mask per sample")
    residual = (out.float() - y.float()).masked_fill(~mask, 0.)
    # A zero count gives NaN and the finite-loss guard rejects the batch.
    return residual.square().sum() / (mask.sum() * y.shape[1])


def adjacent_indices(y, gen):
    b, _, h, w = y.shape
    if h % 2 or w % 2:
        raise ValueError("Neighbor2Neighbor requires even training crop dimensions")
    # Flatten each 2x2 block in row-major order. Flip one coordinate bit.
    choices = torch.randint(8, (b, 1, 1, h//2, w//2), device=y.device, generator=gen)
    first = choices // 2
    second = first ^ (1 + choices % 2)
    return first, second


def sample(y, index):
    b, c, h, w = y.shape
    blocks = F.pixel_unshuffle(y, 2).reshape(b, c, 4, h//2, w//2)
    return blocks.gather(2, index.expand(-1, c, -1, -1, -1)).squeeze(2)


def neighbor_loss(pred, target, correction, epoch):
    d = pred.float() - target.float()
    return d.square().mean() + (2. * epoch / 600.) * (d - correction.detach().float()).square().mean()


@torch.no_grad()
def guidance(model, y):
    # Use batch statistics for the auxiliary pass without
    # updating the running statistics.
    tracked = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)
               and m.training and m.track_running_stats]
    try:
        for m in tracked:
            m.track_running_stats = False
        return model(y)
    finally:
        for m in tracked:
            m.track_running_stats = True


def objective(model, method, y, seed, epoch, amp=True):
    if method not in METHODS or not 1 <= epoch <= 600:
        raise ValueError("Invalid method or epoch")
    gen = torch.Generator(device=y.device).manual_seed(seed)
    if method == "noise2self":
        z, mask = n2s_input(y, gen)
        with torch.autocast(y.device.type, dtype=torch.float16, enabled=amp):
            pred = model(z)
        return masked_mse(pred, y, mask)
    i, j = adjacent_indices(y, gen)
    x, t = sample(y, i), sample(y, j)
    # Separate autocast contexts prevent no-grad weight casts from being
    # cached for the differentiable forward pass.
    with torch.autocast(y.device.type, dtype=torch.float16, enabled=amp):
        guide = guidance(model, y)
    delta = sample(guide.float(), i) - sample(guide.float(), j)
    with torch.autocast(y.device.type, dtype=torch.float16, enabled=amp):
        pred = model(x)
    return neighbor_loss(pred, t, delta, epoch)


@torch.inference_mode()
def masked_prediction(predict, y, seed):
    """Reconstruct the image from the pixels held out in each of 25 masked passes."""
    gen = torch.Generator(device=y.device).manual_seed(seed)
    labels = torch.randint(25, (y.shape[0], 1, *y.shape[-2:]), device=y.device, generator=gen)
    result = torch.zeros_like(y)
    for phase in range(25):
        z, mask = n2s_input(y, gen, labels, phase)
        result = torch.where(mask, predict(z), result)
    return result

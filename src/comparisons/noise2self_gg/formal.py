"""DnCNN, noise simulation, tiled inference and image metrics."""


import hashlib
import math
import os
import json
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

LOW, HIGH, RANGE, DYNAMIC_RANGE = 0., 1., 1., 1.



def derive_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8],
                          "little") & ((1 << 63) - 1)


def stable_seed(base: int, *parts: object) -> int:
    payload = "|".join([str(base), *(str(x) for x in parts)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def image_ssim(x: torch.Tensor, estimate: torch.Tensor) -> float:
    """Standard 11x11 Gaussian-window SSIM, averaged over RGB and pixels."""
    coordinates = torch.arange(11, device=x.device, dtype=torch.float32) - 5.0
    kernel_1d = torch.exp(-0.5 * (coordinates / 1.5).square())
    kernel_1d /= kernel_1d.sum()
    kernel = (kernel_1d[:, None] * kernel_1d[None, :])[None, None]
    kernel = kernel.expand(x.shape[1], 1, 11, 11)

    def smooth(value: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(value, (5, 5, 5, 5), mode="reflect"), kernel, groups=value.shape[1])

    x = x.float()
    estimate = estimate.float()
    mu_x, mu_e = smooth(x), smooth(estimate)
    sigma_x = (smooth(x.square()) - mu_x.square()).clamp_min(0)
    sigma_e = (smooth(estimate.square()) - mu_e.square()).clamp_min(0)
    sigma_xe = smooth(x * estimate) - mu_x * mu_e
    c1 = (0.01 * DYNAMIC_RANGE) ** 2
    c2 = (0.03 * DYNAMIC_RANGE) ** 2
    score = ((2 * mu_x * mu_e + c1) * (2 * sigma_xe + c2)) / (
        (mu_x.square() + mu_e.square() + c1) * (sigma_x + sigma_e + c2)
    )
    return float(score.mean())


class DnCNN(nn.Module):
    def __init__(self, depth=17, width=64):
        super().__init__(); layers=[nn.Conv2d(3,width,3,padding=1),nn.ReLU(inplace=True)]
        for _ in range(depth-2): layers += [nn.Conv2d(width,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(width,3,3,padding=1)]; self.body=nn.Sequential(*layers)
    def forward(self,x):
        u=(x-LOW)/RANGE
        return LOW+RANGE*(u-self.body(u))


def draw(x,k,seed,gamma,sigma,ell):
 g=torch.Generator(device=x.device).manual_seed(seed)
 if k=='pg': y=torch.poisson(x/gamma,generator=g)*gamma
 else: y=torch._standard_gamma(torch.full_like(x,float(ell)),generator=g)*x/ell
 if k=='gp': return torch.poisson(y/gamma,generator=g)*gamma
 return y+sigma*torch.randn(y.shape,dtype=y.dtype,device=x.device,generator=g)


def tiled(model, image, core=512, halo=32):
    _, _, h, w = image.shape
    restored = torch.empty_like(image)
    for top in range(0, h, core):
        for left in range(0, w, core):
            bottom, right = min(h, top + core), min(w, left + core)
            # Keep edge tiles large enough for efficient GPU convolution.
            ct, cl = max(0, bottom - core), max(0, right - core)
            t, l = max(0, ct - halo), max(0, cl - halo)
            b, r = min(h, bottom + halo), min(w, right + halo)
            pred = model(image[:, :, t:b, l:r])
            restored[:, :, top:bottom, left:right] = pred[:, :, top-t:bottom-t, left-l:right-l]
    return restored


def learning_rate(epoch):
    if epoch <= 200:
        return 1e-3
    if epoch <= 330:
        return 1e-4
    return 1e-5


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                     delete=False) as handle:
        pending = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            pending.unlink()
            raise
    try:
        os.replace(str(pending), str(path))
    finally:
        if pending.exists():
            pending.unlink()


def write_json(path, content):
    encoded = (json.dumps(content, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda handle: handle.write(encoded))


def make_scaler():
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", init_scale=128.0)
    return torch.cuda.amp.GradScaler(init_scale=128.0)

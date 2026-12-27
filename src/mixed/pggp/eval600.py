"""Full-image validation for the fixed-observation, 600-epoch mixed-noise runs."""
import argparse
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch


LOW, HIGH = 0.0, 1.0
# The mixed-noise training runners use five draws per image for preliminary scale selection.
# Use evaluate.py for the reported DIV2K results.
J = 5


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(folder, epoch):
    return folder / f"checkpoint_e{epoch:03d}.pt"


def load_model(path, epoch, device):
    from train_candidates import DnCNN
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["epoch"] != epoch:
        raise ValueError(f"Expected epoch {epoch}, found {state['epoch']} in {path}")
    model = DnCNN()
    model.load_state_dict(state["model"])
    return model.to(device).eval()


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


def metrics(pred, x, nm):
    output = pred.clamp(LOW, HIGH)
    mse = (output - x).square().mean(dtype=torch.float64).item()
    psnr = 10 * math.log10((HIGH - LOW) ** 2 / max(mse, 1e-15))
    return {"psnr_db": psnr, "ssim": float(nm.image_ssim(x, output)), "mse": mse}


def restore_mc(model, y, image_id, kind, pct, nm, scoring):
    params = ACTIVE_PARAMS
    tau = pct / 100.0
    total = torch.zeros_like(y)
    cross = torch.zeros((), device=y.device, dtype=torch.float64)
    for j in range(J):
        seed = nm.stable_seed(0, "fixed-y-val-aux", kind, image_id, j)
        if scoring:
            z, target = nm.make_pair(y, kind, tau, params, seed, 24 if kind == "gg" else 8)
        else:
            # Same operations/order as make_pair, without constructing an unused target.
            nm.seed_all(seed)
            eta = tau * torch.randn_like(y) if kind == "pg" else (tau / math.sqrt(3.0)) * nm.student_t3_like(y)
            z = y + eta
        f = tiled(model, z)
        total.add_(f)
        if scoring:
            cross += (f * target).mean(dtype=torch.float64)
    mean = total.div_(J)
    score = (mean.square().mean(dtype=torch.float64) - 2 * cross / J).item() if scoring else None
    return mean, score


def dataset(args, with_clean):
    from fixed_observations import FixedDataset
    ds = FixedDataset(args.data, args.kind, supervised=with_clean, split="val", crop=0, seed=0)
    if len(ds) != 100:
        raise ValueError(f"Expected 100 full-resolution validation observations, found {len(ds)}")
    return ds


@torch.inference_mode()
def evaluate(args, ds, ckpt, epoch, pct, phase, report):
    import noise_models as nm
    identity = {"phase": phase, "kind": args.kind, "tau": None if pct is None else pct / 100,
                "epoch": epoch, "weights_sha256": digest(ckpt), "manifest_sha256": ds.manifest_sha256,
                "draws": 1 if pct is None else J, "tile_core": 512, "halo": 32}
    partial = report.with_suffix(".partial.json")
    cache = report if report.exists() else partial
    data = read_json(cache) if cache.exists() else {"identity": identity, "rows": []}
    if data["identity"] != identity:
        raise ValueError(f"Saved evaluation has incompatible inputs: {cache}")
    rows = data["rows"]
    if report.exists() and len(rows) == len(ds):
        return data
    model = load_model(ckpt, epoch, args.device)
    for i in range(len(rows), len(ds)):
        obs = ds[i]
        image_id = int(obs["id"])
        y = obs["y"].unsqueeze(0).to(args.device)
        if phase == "q":
            if "x" in obs:
                raise RuntimeError("Q dataset unexpectedly exposes a clean reference")
            _, q = restore_mc(model, y, image_id, args.kind, pct, nm, True)
            row = {"q_mc5": q}
        else:
            x = obs["x"].unsqueeze(0).to(args.device)
            pred = (tiled(model, y) if pct is None else
                    restore_mc(model, y, image_id, args.kind, pct, nm, False)[0])
            row = metrics(pred, x, nm)
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError(f"Nonfinite {phase} metric on {image_id}")
        rows.append({"image_id": image_id, **row})
        if len(rows) % 5 == 0:
            write_json(partial, data)
            print(f"{args.kind} {ckpt.parent.name} E{epoch:03d} {phase} {len(rows)}/100", flush=True)
    if len({row["image_id"] for row in rows}) != 100:
        raise ValueError("Validation image IDs are not unique")
    data["mean"] = {name: math.fsum(row[name] for row in rows) / len(rows)
                    for name in rows[0] if name != "image_id"}
    write_json(report, data)
    partial.unlink(missing_ok=True)
    return data


def atomic_checkpoint(src, dst):
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def once(args, ds, epoch):
    folder = args.runs / args.kind / "supervised"
    ckpt = snapshot(folder, epoch)
    report = folder / "validation" / f"e{epoch:03d}.json"
    # Pruning is opt-in. A previously evaluated snapshot may already be pruned.
    if ckpt.exists():
        result = evaluate(args, ds, ckpt, epoch, None, "supervised", report)
    else:
        result = read_json(report)
    if (result["identity"]["manifest_sha256"] != ds.manifest_sha256 or
            result["identity"]["epoch"] != epoch or len(result["rows"]) != 100):
        raise ValueError(f"Invalid validation record: {report}")
    score = result["mean"]["psnr_db"]
    best_path = folder / "best_validation.json"
    best = read_json(best_path) if best_path.exists() else None
    if best and best["manifest_sha256"] != ds.manifest_sha256:
        raise ValueError(f"Incompatible best-checkpoint record: {best_path}")
    if best is None or score > best["psnr_db"]:
        atomic_checkpoint(ckpt, folder / "checkpoint_best.pt")
        write_json(best_path, {**result["identity"], **result["mean"]})
    print(json.dumps({"kind": args.kind, "supervised_epoch": epoch, **result["mean"]}), flush=True)
    if args.prune_supervised and epoch < 300:
        ckpt.unlink(missing_ok=True)



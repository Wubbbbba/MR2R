"""Train one DnCNN from fixed observations and retain ten-epoch snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import fixed_observations as data_module
import noise_models as nm
import train_candidates
from fixed_observations import FixedDataset
from train_candidates import DnCNN


def learning_rate(epoch):
    if epoch <= 200:
        return 1e-3
    if epoch <= 330:
        return 1e-4
    return 1e-5


def config_for(args, ds):
    sources = [__file__, data_module.__file__, nm.__file__, train_candidates.__file__]
    return {
        "kind": args.kind, "mode": args.mode, "tau": args.tau, "seed": args.seed,
        "manifest_sha256": ds.manifest_sha256,
        "source_sha256": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources},
        "train_images": 800, "epochs": 600, "batch_size": 4, "crop": 512,
        "lr_by_epoch": [[1, 200, 1e-3], [201, 330, 1e-4], [331, 600, 1e-5]],
        "optimizer": "Adam", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0,
        "amp_dtype": "float16", "grad_clip_norm": 5.0, "gg_quadrature_order": 24,
        "noise_parameters": args.params, "physical_range": [0.0, 1.0],
        "architecture": "DnCNN-17 width 64, RGB", "torch_version": str(torch.__version__),
    }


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


def snapshot(latest,epoch):
    if epoch%10:return
    dest=latest.with_name("checkpoint_e%03d.pt"%epoch)
    if dest.exists():return
    if epoch in (300,400,600):
        try:
            os.link(latest,dest)
            return
        except OSError: pass
    state=torch.load(latest,map_location="cpu",weights_only=False)
    if epoch not in (300,400,600):
        state={k:state[k] for k in ("epoch","model","config")}
    atomic_write(dest,lambda f:torch.save(state,f))

def make_scaler():
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", init_scale=128.0)
    return torch.cuda.amp.GradScaler(init_scale=128.0)


def evaluate_supervised(args,epoch):args.callback(epoch)

def train_step(args, batch, model, opt, scaler, device, params, epoch, index):
    noisy = batch["y"].to(device, non_blocking=True)
    if args.mode == "self":
        if "x" in batch:
            raise ValueError("Unexpected clean image in the self-supervised loader")
        pair_seed = nm.stable_seed(args.seed, "fixed_y_aux", args.kind, epoch, index)
        inputs, targets = nm.make_pair(noisy, args.kind, args.tau, params, pair_seed, 24)
    else:
        inputs = noisy
        targets = batch["x"].to(device, non_blocking=True)

    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        predictions = model(inputs)
        loss = F.mse_loss(predictions.float(), targets.float())
    loss_value = loss.detach().item()
    if not math.isfinite(loss_value):
        raise FloatingPointError("Nonfinite loss at epoch %d batch %d" % (epoch, index))
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item()
    target_max = targets.detach().abs().amax().item()
    if not math.isfinite(grad_norm):
        scale = scaler.get_scale()
        if scale <= 1e-5:
            raise FloatingPointError("Invalid gradient at minimum loss scale")
        scaler.update(new_scale=scale * 0.5)
        return loss_value, None, target_max
    scaler.step(opt)
    scaler.update()
    return loss_value, grad_norm, target_max


def run(args, ds, config, device):
    torch.manual_seed(nm.stable_seed(args.seed, "fixed_y_model_init"))
    torch.cuda.manual_seed_all(nm.stable_seed(args.seed, "fixed_y_model_init"))
    model = DnCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate(1))
    scaler = make_scaler()
    latest = args.out / "checkpoint_latest.pt"
    history = []
    start = 1
    if not args.smoke:
        protocol = args.out / "protocol.json"
        if protocol.exists() and json.loads(protocol.read_text()) != config:
            raise ValueError("Existing protocol differs from requested configuration")
        if latest.exists():
            state = torch.load(str(latest), map_location="cpu", weights_only=False)
            if state["config"] != config:
                raise ValueError("Checkpoint configuration differs from requested configuration")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            start = state["epoch"] + 1
            history = state["history"]
            del state
            snapshot(latest, start-1)
            write_json(args.out / "history.json", history)
            if args.eval_every10:
                for saved in sorted(args.out.glob("checkpoint_e[0-9][0-9][0-9].pt")):
                    evaluate_supervised(args, int(saved.stem[-3:]))
        elif any(args.out.glob("checkpoint_*.pt")):
            raise ValueError("Found snapshots without checkpoint_latest.pt.")
        if not protocol.exists():
            write_json(protocol, config)
    if start > 600:
        print(json.dumps({"event": "complete", "epoch": 600}), flush=True)
        return
    print(json.dumps({"event": "initialization" if start == 1 else "resume",
                      "start_epoch": start, "kind": args.kind, "mode": args.mode,
                      "tau": args.tau, "manifest_sha256": ds.manifest_sha256,
                      "model_init_seed": nm.stable_seed(args.seed, "fixed_y_model_init"),
                      "device": str(device), "gpu": torch.cuda.get_device_name(device)}), flush=True)

    model.train()
    for epoch in range(start, 601):
        ds.set_epoch(epoch)
        generator = torch.Generator()
        generator.manual_seed(nm.stable_seed(args.seed, "fixed_y_order", epoch))
        loader = DataLoader(ds, batch_size=4, shuffle=True, generator=generator,
                            num_workers=args.workers, pin_memory=True, drop_last=False)
        lr = learning_rate(epoch)
        for group in opt.param_groups:
            group["lr"] = lr
        began = time.monotonic()
        skipped, total_loss, max_norm, target_peak = 0, 0.0, 0.0, 0.0
        for index, batch in enumerate(loader):
            loss, norm, target_max = train_step(args, batch, model, opt, scaler, device,
                                                config["noise_parameters"], epoch, index)
            total_loss += loss
            target_peak = max(target_peak, target_max)
            if norm is None:
                skipped += 1
                print(json.dumps({"event": "amp_overflow", "epoch": epoch, "batch": index,
                                  "new_scale": scaler.get_scale()}), flush=True)
                continue
            max_norm = max(max_norm, norm)
            if epoch == start and index == skipped:
                print(json.dumps({"event": "smoke_passed" if args.smoke else "first_update",
                                  "epoch": epoch, "batch": index, "lr": lr, "kind": args.kind,
                                  "mode": args.mode, "tau": args.tau, "loss": loss,
                                  "grad_norm": norm, "target_abs_max": target_max,
                                  "image_ids": batch["id"].tolist()}), flush=True)
                if args.smoke:
                    return
        if skipped == len(loader):
            raise FloatingPointError("No finite gradient steps in epoch %d" % epoch)
        record = {"epoch": epoch, "lr": lr, "loss": total_loss / len(loader),
                  "updates": len(loader)-skipped, "amp_skips": skipped, "max_grad_norm": max_norm,
                  "target_abs_max": target_peak,
                  "seconds": round(time.monotonic()-began, 3)}
        history.append(record)
        state = {"config": config, "epoch": epoch, "model": model.state_dict(),
                 "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "history": history}
        atomic_write(latest, lambda handle: torch.save(state, handle))
        snapshot(latest, epoch)
        write_json(args.out / "history.json", history)
        print(json.dumps({"event": "epoch", **record}), flush=True)
        if args.eval_every10 and epoch % 10 == 0:
            opt.zero_grad(set_to_none=True)
            evaluate_supervised(args, epoch)
    print(json.dumps({"event": "complete", "epoch": 600}), flush=True)



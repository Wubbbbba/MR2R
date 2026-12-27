"""Retry nonfinite GP forward passes in FP32 and log each retry."""
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import stage
import train600


standard_step = train600.train_step
policy_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def record_retry(path, event):
    previous = []
    if path.exists():
        previous = [json.loads(line) for line in path.read_text().splitlines() if line]
    batches = {(row["epoch"], row["batch"]) for row in previous}
    batches.add((event["epoch"], event["batch"]))
    event.update(attempt_count=len(previous) + 1, distinct_batches=len(batches))
    line = json.dumps(event, allow_nan=False)
    with path.open("a") as file:
        print(line, file=file, flush=True)
        os.fsync(file.fileno())
    print(line, flush=True)


def gp_step(args, batch, model, opt, scaler, device, params, epoch, index):
    step_args = (args, batch, model, opt, scaler, device, params, epoch, index)
    # BatchNorm changes its running statistics even if the loss check fails.
    buffers = [(buf, buf.detach().clone()) for buf in model.buffers()]
    try:
        return standard_step(*step_args)
    except FloatingPointError as error:
        if str(error) != f"Nonfinite loss at epoch {epoch} batch {index}":
            raise

    with torch.no_grad():
        for buf, saved in buffers:
            buf.copy_(saved)

    forward = model.forward

    def forward_fp32(inputs):
        with torch.autocast(device_type="cuda", enabled=False):
            return forward(inputs.float())

    event = dict(event="fp32_forward_retry", kind=args.kind, mode=args.mode,
                 tau=args.tau, epoch=epoch, batch=index, image_ids=batch["id"].tolist(),
                 wrapper_sha256=policy_sha256, status="failed")
    try:
        # standard_step reconstructs the same pair using its epoch/batch seed.
        with patch.object(model, "forward", forward_fp32):
            result = standard_step(*step_args)
        loss, norm, _ = result
        event.update(loss=loss, grad_norm=norm,
                     status="updated" if norm is not None else "gradient_step_skipped")
        return result
    finally:
        record_retry(args.out / "precision_retries.jsonl", event)


if __name__ == "__main__":
    if sys.argv[1:] not in (["gp_quarter"], ["gp_base"], ["gp_quarter", "gp_base"]):
        sys.exit("Invalid GP group.")
    print("GP FP32 forward retry enabled", policy_sha256, flush=True)
    train600.train_step = gp_step
    stage.main()

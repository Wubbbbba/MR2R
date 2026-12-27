"""Build and read one immutable noisy DIV2K observation per scene and noise model."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


SCHEMA = 1
ID_RANGES = {"train": range(1, 801), "val": range(801, 901)}
PARAMS = {
    "pg": {"gamma": 0.25, "sigma": 0.25},
    "gg": {"ell": 4, "sigma": 0.25},
    "gp": {"ell": 4, "gamma": 0.25},
}
LOW, HIGH = 0.0, 1.0


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def derive_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8],
                          "little") & ((1 << 63) - 1)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix="." + path.name + ".", dir=str(path.parent),
                            delete=False) as tmp:
        name = tmp.name
        try:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            os.unlink(name)
            raise
    try:
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def save_json(path, value):
    data = (json.dumps(value, sort_keys=True, indent=1) + "\n").encode()
    atomic_write(path, lambda out: out.write(data))


@contextmanager
def build_lock(path):
    # Advisory locks release even if the builder is interrupted.
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if not stream.tell():
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def discover(root, split):
    root = Path(root).resolve(strict=True)
    name = "DIV2K_train_HR" if split == "train" else "DIV2K_valid_HR"
    if (root / name).is_dir():
        root = root / name
    expected = {f"{i:04d}" for i in ID_RANGES[split]}
    images = {}
    for p in sorted(root.rglob("*.png")):
        if p.stem not in expected:
            continue
        i = int(p.stem)
        if i in images:
            raise ValueError(f"Ambiguous clean source for {i:04d}: {p}, {images[i]}")
        images[i] = p.resolve(strict=True)
    if set(images) != set(ID_RANGES[split]):
        raise ValueError(f"{root}: missing {split} IDs {sorted(set(ID_RANGES[split])-set(images))[:12]}")
    return images


def source_pixels(path, coords=None):
    with Image.open(path) as image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        if coords is not None:
            image = image.crop(coords)
        a = np.array(image, dtype=np.float32) / 255.0
    a *= HIGH - LOW
    a += LOW
    return a


@torch.no_grad()
def observation(clean, kind, seed, device):
    """HWC on disk and during simulation. GP count storage converts losslessly to physical Y."""
    x = torch.from_numpy(clean).to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    if kind == "pg":
        y = torch.poisson(x / 0.25, generator=g) * 0.25
    else:
        y = torch._standard_gamma(torch.full_like(x, 4.0), generator=g) * x / 4
    if kind == "gp":
        counts = torch.poisson(y / 0.25, generator=g).cpu().numpy()
        if not np.isfinite(counts).all() or counts.min() < 0 or counts.max() > 2**24:
            raise ValueError("GP counts out of exact float32 integer range")
        dtype = np.uint8 if counts.max() <= 255 else np.uint16 if counts.max() <= 65535 else np.uint32
        return counts.astype(dtype)
    y += 0.25 * torch.randn(y.shape, dtype=y.dtype, device=device, generator=g)
    a = y.cpu().numpy()
    if not np.isfinite(a).all():
        raise ValueError(f"{kind}: nonfinite observation")
    return a


def check_blob(path, row, kind):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    valid = ("uint8", "uint16", "uint32") if kind == "gp" else ("float32",)
    if list(a.shape) != row["shape"] or str(a.dtype) != row["dtype"] or str(a.dtype) not in valid:
        raise ValueError(f"Incompatible observation header: {path}")
    if digest(path) != row["sha256"]:
        raise ValueError(f"Observation checksum mismatch: {path}")


class FixedDataset(Dataset):
    """With supervised=True, the loader reads clean image paths from the catalog for the selected split."""
    def __init__(self, root, kind, supervised, split="train", crop=512, seed=0):
        self._configure(root, kind, supervised, split, crop, seed, require_ready=True)

    def _configure(self, root, kind, supervised, split, crop, seed, require_ready):
        if kind not in PARAMS or split not in ID_RANGES or int(crop) < 0:
            raise ValueError("Unknown kind, split, or negative crop")
        self.root = Path(root)
        self.kind = kind
        self.supervised = bool(supervised)
        self.split = split
        self.crop = int(crop)
        self.seed = int(seed)
        self.epoch = 1
        base = self.root / kind
        path = base / "manifest.json"
        self.manifest_sha256 = digest(path)
        if require_ready:
            ready = read_json(base / "READY.json")
            if ready.get("manifest_sha256") != self.manifest_sha256 or ready.get("schema") != SCHEMA:
                raise ValueError(f"{base}: incomplete observation set, verification required")
        manifest = read_json(path)
        if manifest.get("physical_range") != [LOW, HIGH] or manifest["schema"] != SCHEMA or manifest["kind"] != kind or manifest["parameters"] != PARAMS[kind]:
            raise ValueError(f"{base}: incompatible observation manifest")
        self.rows = manifest["splits"][split]
        if [r["id"] for r in self.rows] != list(ID_RANGES[split]):
            raise ValueError(f"{base}: wrong {split} IDs")
        if self.supervised:
            self.clean_paths = read_json(self.root / "clean_sources" / (kind + ".json"))[split]

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, ep):
        if int(ep) < 1:
            raise ValueError("Epochs start at 1")
        self.epoch = int(ep)

    def _coords(self, row):
        h, w, c = row["shape"]
        if c != 3 or self.crop > min(h, w):
            raise ValueError(f"Invalid source shape or crop for {row['id']:04d}: {row['shape']}")
        if not self.crop:
            return 0, 0, w, h
        rng = np.random.default_rng(derive_seed("crop", self.seed, self.epoch, row["id"]))
        top = int(rng.integers(h-self.crop+1))
        left = int(rng.integers(w-self.crop+1))
        return left, top, left+self.crop, top+self.crop

    def _x(self, row, coords):
        a = source_pixels(Path(self.clean_paths[str(row["id"])]), coords)
        return torch.from_numpy(a).permute(2, 0, 1).contiguous()

    def clean_image(self, index):
        if not self.supervised:
            raise PermissionError("Clean images require the supervised or diagnostic reader")
        row = self.rows[index]
        return self._x(row, self._coords(row))

    def __getitem__(self, index):
        row = self.rows[index]
        left, top, right, bottom = coords = self._coords(row)
        stored = np.load(self.root / self.kind / row["path"], mmap_mode="r", allow_pickle=False)
        a = np.array(stored[top:bottom, left:right], dtype=np.float32)
        if self.kind == "gp":
            a *= 0.25
        sample = {"id": row["id"], "top": top, "left": left,
                  "y": torch.from_numpy(a).permute(2, 0, 1).contiguous()}
        if self.supervised:
            sample["x"] = self._x(row, coords)
        return sample


def check_reader(root, kind):
    """Use the actual training readers in both roles and check overlapping pixels across epochs."""
    for split in ID_RANGES:
        def dataset(supervised):
            ds = FixedDataset.__new__(FixedDataset)
            ds._configure(root, kind, supervised, split, 0, 0, require_ready=False)
            return ds
        plain, paired = dataset(False), dataset(True)
        for idx in (0, len(plain)-1):
            row = plain.rows[idx]
            h, w, _ = row["shape"]
            crop = max(1, min(512, h, w))
            paired.crop = plain.crop = crop
            plain.set_epoch(1)
            paired.set_epoch(1)
            a = plain[idx]
            b = paired[idx]
            if "x" in a or not torch.equal(a["y"], b["y"]) or b["x"].shape != a["y"].shape:
                raise ValueError(f"{kind} {row['id']}: inconsistent observations across training roles")
            for ep in range(2, 129):
                plain.set_epoch(ep)
                l, t, right, bottom = plain._coords(row)
                i, j = max(t, a["top"]), max(l, a["left"])
                k, m = min(bottom, a["top"]+crop), min(right, a["left"]+crop)
                if i >= k or j >= m:
                    continue
                other = plain[idx]["y"][:, i-t:k-t, j-l:m-l]
                fixed = a["y"][:, i-a["top"]:k-a["top"], j-a["left"]:m-a["left"]]
                if not torch.equal(other, fixed):
                    raise ValueError(f"{kind} {row['id']}: Y changed between epochs")
                break
            else:
                raise ValueError(f"Couldn't verify overlapping crops for {kind} {row['id']}")


def verify(root, kind, rehash=True):
    base = root / kind
    manifest = read_json(base / "manifest.json")
    catalogs = read_json(root / "clean_sources" / (kind + ".json"))
    previous = set()
    for split, ids in ID_RANGES.items():
        rows = manifest["splits"][split]
        if [r["id"] for r in rows] != list(ids):
            raise ValueError(f"{split}: incomplete scene list")
        source_hashes = {r["source_sha256"] for r in rows}
        if len(source_hashes) != len(rows) or previous.intersection(source_hashes):
            raise ValueError("Duplicate source files within or across splits")
        previous.update(source_hashes)
        if rehash:
            for row in rows:
                if digest(Path(catalogs[split][str(row["id"])])) != row["source_sha256"]:
                    raise ValueError(f"{kind} {row['id']}: clean source checksum mismatch")
                check_blob(base / row["path"], row, kind)
    check_reader(root, kind)
    return {"schema": SCHEMA, "manifest_sha256": digest(base / "manifest.json"),
            "train": len(ID_RANGES["train"]), "val": len(ID_RANGES["val"])}


def build(root, kind, sources, seed, device):
    base = root / kind
    base.mkdir(parents=True, exist_ok=True)
    with build_lock(base / ".build.lock"):
        config = {"schema": SCHEMA, "kind": kind, "parameters": PARAMS[kind], "seed": seed,
                  "physical_range": [LOW, HIGH], "storage": "HWC_npy_integer_counts" if kind == "gp" else "HWC_npy_float32"}
        config_file = base / "configuration.json"
        if config_file.exists() and read_json(config_file) != config:
            raise ValueError(f"{base}: cached observations belong to another configuration")
        if not config_file.exists():
            save_json(config_file, config)
        catalog = {split: {str(i): str(p) for i,p in items.items()} for split,items in sources.items()}
        catalog_path = root / "clean_sources" / (kind + ".json")
        if catalog_path.exists() and read_json(catalog_path) != catalog:
            raise ValueError(f"Clean source paths changed from {catalog_path}")
        if not catalog_path.exists():
            save_json(catalog_path, catalog)
        device = torch.device(device)
        environment = {"torch": str(torch.__version__), "numpy": str(np.__version__),
                       "cuda": torch.version.cuda, "device": device.type}
        if device.type == "cuda":
            environment["gpu"] = torch.cuda.get_device_name(device)
        if (base / "READY.json").exists():
            if verify(root, kind) != read_json(base / "READY.json"):
                raise ValueError(f"{base}: completed manifest was modified")
            print(f"{kind}: existing fixed observations verified", flush=True)
            return
        manifest = dict(config, splits={})
        for split in ID_RANGES:
            rows = []
            for n, (i, path) in enumerate(sorted(sources[split].items()), 1):
                rel = f"{split}/{i:04d}.npy"
                out = base / rel
                record = base / "records" / split / f"{i:04d}.json"
                source_sha = digest(path)
                noise_seed = derive_seed("fixed-observation-v1", seed, kind, split, i)
                if record.exists():
                    row = read_json(record)
                    if (row["id"],row["path"],row["source_sha256"],row["seed"]) != (i,rel,source_sha,noise_seed):
                        raise ValueError(f"{record}: input changed while resuming")
                    check_blob(out, row, kind)
                else:
                    clean = source_pixels(path)
                    a = observation(clean, kind, noise_seed, device)
                    if shutil.disk_usage(base).free < a.nbytes + (16 << 20):
                        raise OSError(f"Insufficient free space for {out}; safe to resume")
                    atomic_write(out, lambda f: np.save(f, a, allow_pickle=False))
                    row = {"id": i, "path": rel, "seed": noise_seed, "source_sha256": source_sha,
                           "sha256": digest(out), "shape": list(a.shape), "dtype": str(a.dtype),
                           "environment": environment}
                    save_json(record, row)
                    del a, clean
                rows.append(row)
                if n == 1 or n % 25 == 0 or n == len(sources[split]):
                    print(f"{kind}/{split} {n}/{len(sources[split])}", flush=True)
            manifest["splits"][split] = rows
        save_json(base / "manifest.json", manifest)
        ready = verify(root, kind, rehash=False)  # Manifest assembly computes the source and observation hashes.
        save_json(base / "READY.json", ready)
        print(f"{kind}: READY {ready['manifest_sha256']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    for cmd in ("build", "verify"):
        sub = subs.add_parser(cmd)
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--kinds", nargs="+", choices=sorted(PARAMS), required=True)
        if cmd == "build":
            sub.add_argument("--train-root", type=Path, required=True)
            sub.add_argument("--val-root", type=Path, required=True)
            sub.add_argument("--device", default="cpu")
            sub.add_argument("--seed", type=int, default=20261202)
    args = p.parse_args()
    if args.command == "build":
        sources = {"train": discover(args.train_root, "train"), "val": discover(args.val_root, "val")}
    for kind in args.kinds:
        if args.command == "build":
            build(args.data, kind, sources, args.seed, args.device)
        else:
            expected = verify(args.data, kind)
            if expected != read_json(args.data / kind / "READY.json"):
                raise ValueError(f"{kind}: READY mismatch")
            print(f"{kind}: verified {expected['manifest_sha256']}", flush=True)


if __name__ == "__main__":
    main()


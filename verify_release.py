"""Verify exported tables, bootstrap votes and optional checkpoints. No GPU or DIV2K needed."""
import argparse, csv, hashlib, math, statistics
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
def read(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def verify_weights(folder, index):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    assert (folder/"MODEL_INDEX.csv").read_bytes() == (ROOT/"MODEL_INDEX.csv").read_bytes()
    layers = [nn.Conv2d(3,64,3,padding=1), nn.ReLU(True)]
    for _ in range(15):
        layers.extend([nn.Conv2d(64,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(True)])
    layers.append(nn.Conv2d(64,3,3,padding=1))
    net = nn.Module()
    net.body = nn.Sequential(*layers)
    net.eval()
    x = torch.linspace(0,1,3*32*32).reshape(1,3,32,32)
    with torch.inference_mode():
        for row in index:
            for key,h in [("calibrated","calibrated_sha256"),("original","source_sha256")]:
                path = folder/row[key]
                assert hashlib.sha256(path.read_bytes()).hexdigest()==row[h], path
                state = torch.load(path,map_location="cpu",weights_only=True)
                if key=="calibrated":
                    assert (state["meta"]["group"],state["meta"]["tag"])==(row["group"],row["model"])
                    assert len(state["stats"])==15 and all(l["n"]==800*512**2 for l in state["stats"])
                net.load_state_dict(state.get("model",state),strict=True)
                assert torch.isfinite(x-net.body(x)).all(), path
    print("78 original and 78 calibrated states verified on CPU")

def main():
    if not __debug__:raise SystemExit("Run without -O")
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path)
    args=p.parse_args()
    read_table=lambda name:read(ROOT/"results"/(name+".csv"))
    index=read(ROOT/"MODEL_INDEX.csv")
    records={}
    for row in read_table("per_image"):
        key=row["group"],row["model"]
        records.setdefault(key,[]).append(row)
    assert len(records)==len(index)==78
    averages={}
    for row in index:
        key=row["group"],row["model"]
        items=sorted(records[key],key=lambda r:int(r["image"]))
        assert [int(r["image"]) for r in items]==list(range(801,901))
        records[key]=items
        averages[key]=row
        for col in ("Q","MSE","PSNR","SSIM","clipped_mse","clipped_psnr_db","clipped_ssim"):
            if col=="Q" and not row[col]:
                assert key[1] in ("sup","supervised") and all(not r[col] for r in items)
                continue
            assert math.isclose(statistics.mean(float(r[col]) for r in items),float(row[col]),abs_tol=1e-10), (key,col)
    assert all(all(averages[r["group"],r["model"]][k]==v for k,v in r.items()) for r in read_table("models"))
    bootstrap={r["group"]:r for r in read_table("bootstrap")}
    idx=np.random.default_rng(20261219).multinomial(100,[.01]*100,size=10000)
    for row in read_table("groups"):
        g=row["group"]
        tags=sorted(t for gg,t in averages if gg==g and averages[g,t]["Q"])
        assert len(tags)==(9 if "_" in g else 5)
        best=lambda col,op:op(tags,key=lambda t:float(averages[g,t][col]))
        q=best("Q",min)
        assert q==row["chosen"] and averages[g,q]["Q_selected"]=="1"
        assert row["lowest_MSE"]==best("MSE",min)
        assert row["projected_best"]==best("clipped_psnr_db",max)
        if "_" in g:
            scores=np.array([[float(r["Q"]) for r in records[g,t]] for t in tags]).T
            votes=np.bincount((idx@scores).argmin(1),minlength=9)
            assert votes.tolist()==[int(bootstrap[g]["votes_"+str(i)]) for i in range(1,10)]
        print(g,q,round(float(averages[g,q]["clipped_psnr_db"]),4))
    print("Verified 7,800 image records, nine selections and bootstrap vote counts for six settings.")
    if args.models:verify_weights(args.models,index)
if __name__=="__main__":main()

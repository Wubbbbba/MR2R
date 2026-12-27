"""Stage an isolated Linux workspace. No training is started."""
import argparse,json,shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant",choices=["pggp","gg"])
    p.add_argument("train",type=Path)
    p.add_argument("validation",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    src=Path(__file__).resolve().parent
    root=a.run.resolve()
    for i in range(1,901):
        f=(a.train if i<=800 else a.validation)/f"{i:04d}.png"
        if not f.is_file():p.error(f"Missing {f}")
    root.mkdir(parents=True,exist_ok=False)
    data=root/"data/DIV2K"
    data.mkdir(parents=True)
    for name,folder in [("DIV2K_train_HR",a.train),("DIV2K_valid_HR",a.validation),("validation_HR_full",a.validation)]:
        (data/name).symlink_to(folder.resolve(),target_is_directory=True)
    mixed=root/"mixed_noise/training"
    shutil.copytree(src/"src/mixed"/a.variant,mixed)
    for f in (src/"manifests").glob("*.json"):
        k,l=f.stem.split("_")
        if (k=="gg")!=(a.variant=="gg"):continue
        obs=json.loads(f.read_bytes())
        dest=mixed.parent/"scalar"/f.stem
        dest.mkdir(parents=True)
        (dest/"record.json").write_text(json.dumps(dict(kind=k,level=l,ids_seeds_sha256=obs["inputs"][:800])))
        dst=mixed/"runs"/f.stem
        dst.mkdir(parents=True)
        shutil.copyfile(f,dst/"fixed_y.json")
    (mixed/"LAUNCH").touch()
    if a.variant=="pggp":
        single=root/"single_noise"
        shutil.copytree(src/"src/single",single)
        for k in ("poisson","gamma","gaussian"):
            base=single/"gaussian_run" if k=="gaussian" else single
            (base/"batch4_600"/k).mkdir(exist_ok=True)
        (single/"data").symlink_to(data.parent,target_is_directory=True)
    shutil.copytree(src/"src/calibration",root/"bn_calibration")
    print("Prepared",root)
if __name__=="__main__":main()

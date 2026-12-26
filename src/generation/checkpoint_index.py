"""Compute a checkpoint index using actual local files and a supplied Drive URL."""
import argparse,csv
from pathlib import Path
import hashlib

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,required=True);p.add_argument("--original-url",required=True)
    p.add_argument("--checkpoints",type=Path,required=True);p.add_argument("--checkpoint-url",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    files=[(a.original,a.original_url)]+[(f,a.checkpoint_url) for f in sorted(a.checkpoints.glob("vaegan_*.pt"))]+[(f,a.checkpoint_url) for f in sorted(a.checkpoints.glob("*opt_sgd_nesterov_lr0p01_s42_best.pt"))]
    with a.out.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["filename","sha256","size_bytes","cloud_folder_url"])
        for path,url in files:w.writerow([path.name,digest(path),path.stat().st_size,url])
    print(a.out)
if __name__=="__main__":main()

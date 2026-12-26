"""Re-run one adversarial fine-tuning configuration; never overwrite original records."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
import pandas as pd
from src.models.vae import vae_loss
from .common import Discriminator,dataset,batch,load_vae,mse,sha

def train_batch(x,g,d,og,od,weight):
    g.train();d.train();d.requires_grad_(True);od.zero_grad(set_to_none=True)
    with torch.no_grad():
        recon,_,_=g(x)
        fake=g.decoder(torch.randn(len(x),128,device=x.device))
    r,a,b=d(torch.cat([x,recon,fake])).chunk(3)
    bce=nn.functional.binary_cross_entropy_with_logits
    dl=.5*bce(r,torch.ones_like(r))+.25*bce(a,torch.zeros_like(a))+.25*bce(b,torch.zeros_like(b))
    dl.backward();od.step()
    d.requires_grad_(False);d.eval();og.zero_grad(set_to_none=True)
    recon,mu,logvar=g(x)
    fake=g.decoder(torch.randn(len(x),128,device=x.device))
    base,rec,kl=vae_loss(recon,x,mu,logvar,beta=1.)
    a,b=d(torch.cat([recon,fake])).chunk(2)
    adv=.5*(bce(a,torch.ones_like(a))+bce(b,torch.ones_like(b)))
    gl=base+weight*adv
    gl.backward();og.step();d.requires_grad_(True)
    return dict(generator=gl.item(),discriminator=dl.item(),reconstruction=rec.item(),kl=kl.item(),adversarial=adv.item())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True);p.add_argument("--splits",required=True)
    p.add_argument("--original",required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--lambda-adv",type=float,choices=[5,20],required=True)
    p.add_argument("--lr-d",type=float,choices=[1e-4,1e-5],required=True)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--commit",required=True,help="Actual Git commit of the code being run")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    x,y,tr,va=dataset(a.data,a.splits)
    g=load_vae(a.original,a.device)
    torch.manual_seed(42);np.random.seed(42)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(42)
    d=Discriminator().to(a.device)
    og=torch.optim.Adam(g.parameters(),lr=1e-4,betas=(.5,.999))
    od=torch.optim.Adam(d.parameters(),lr=a.lr_d,betas=(.5,.999))
    loader=DataLoader(TensorDataset(torch.from_numpy(x[tr])),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(42))
    history=[];record=dict(status="running",commit=a.commit,seed=42,epochs=20,batch_size=128,latent_dim=128,beta=1.,lambda_adv=a.lambda_adv,lr_generator=1e-4,lr_discriminator=a.lr_d,adam_betas=[.5,.999],history=history,initial_sha256=sha(a.original),device=a.device)
    start=time.perf_counter()
    if a.device.startswith("cuda"):torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(1,21):
            totals={};count=0
            for (raw,) in loader:
                t=raw.permute(0,3,1,2).float().to(a.device)/255
                losses=train_batch(t,g,d,og,od,a.lambda_adv)
                if not all(np.isfinite(v) for v in losses.values()):raise RuntimeError("Nonfinite loss")
                for k,v in losses.items():totals[k]=totals.get(k,0)+v*len(t)
                count+=len(t)
            g.eval()
            row={k:v/count for k,v in totals.items()};row.update(epoch=epoch,val_mse=mse(g,x[va],a.device));history.append(row)
            print(row,flush=True)
            torch.save(dict(epoch=epoch,vae_state_dict=g.state_dict(),discriminator_state_dict=d.state_dict(),optimizer_g=og.state_dict(),optimizer_d=od.state_dict()),a.out/"checkpoint.pt")
            (a.out/"run.json").write_text(json.dumps(record,indent=2))
        torch.save(g.state_dict(),a.out/"final.pt");torch.save(d.state_dict(),a.out/"discriminator.pt")
        record.update(status="completed",sha256=sha(a.out/"final.pt"))
    except BaseException as e:
        record.update(status="failed",error=str(e));raise
    finally:
        record["training_time_s"]=time.perf_counter()-start
        if a.device.startswith("cuda"):record["peak_gpu_memory_mb"]=torch.cuda.max_memory_allocated()/1024**2
        (a.out/"run.json").write_text(json.dumps(record,indent=2))
        pd.DataFrame(history).to_csv(a.out/"history.csv",index=False)
if __name__=="__main__":main()

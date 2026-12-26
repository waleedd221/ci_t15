"""Reproduce Task 3/4 metrics and visualization from frozen checkpoints."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.utils import save_image
from sklearn.metrics import accuracy_score,f1_score
from .common import NAMES,RUNS,CLASSIFIER_SHA,sha,dataset,batch,load_vae,load_stats,fit,sample,decode,mse
from .classifier import SmallResNet18

def class_grid(images,path,name):
    fig,axes=plt.subplots(10,8,figsize=(12,15))
    for c in range(10):
        for j in range(8):
            ax=axes[c,j];ax.imshow(images[c*8+j].permute(1,2,0))
            ax.set_xticks([]);ax.set_yticks([])
            if j==0:ax.set_ylabel(NAMES[c],rotation=0,labelpad=55)
    fig.suptitle(name+" — Class-conditional Gaussian")
    fig.tight_layout();fig.savefig(path,dpi=200,bbox_inches="tight");plt.close(fig)

def nearest(images,x,tr,device,figdir):
    q=images.flatten(1).to(device);best=torch.full((len(q),),float("inf"),device=device)
    idx=torch.zeros(len(q),dtype=torch.long,device=device)
    for i in range(0,len(tr),512):
        real=batch(x[tr[i:i+512]],device).flatten(1)
        d,j=torch.cdist(q,real).min(1);improved=d<best
        best[improved]=d[improved];idx[improved]=j[improved]+i
    idx=idx.cpu().numpy();real=batch(x[tr[idx]],"cpu")
    errors=(images-real).square().flatten(1).mean(1).numpy()
    methods=["Standard Gaussian"]*64+["Fitted Gaussian"]*64+["Class-conditional"]*80
    for method,start,end in [("Standard Gaussian",0,64),("Fitted Gaussian",64,128),("Class-conditional",128,208)]:
        chosen=np.argsort(errors[start:end])[:5]+start
        fig,axes=plt.subplots(2,5,figsize=(12,5))
        for j,k in enumerate(chosen):
            axes[0,j].imshow(images[k].permute(1,2,0));axes[1,j].imshow(real[k].permute(1,2,0))
            axes[0,j].set_title("Generated");axes[1,j].set_title("Closest real")
            axes[0,j].axis("off");axes[1,j].axis("off")
        fig.suptitle(method+" — Nearest neighbors");fig.tight_layout()
        fig.savefig(figdir/(method.replace(" ","_")+"_neighbors.png"),dpi=200);plt.close(fig)
    return pd.DataFrame(dict(Method=methods,Nearest_train_index=tr[idx],Nearest_MSE=errors))

@torch.inference_mode()
def predict(classifier,images,device,quantize=False):
    if quantize:images=(images.clamp(0,1)*255).round()/255
    return np.concatenate([classifier(images[i:i+64].to(device)).argmax(1).cpu().numpy() for i in range(0,len(images),64)])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True);p.add_argument("--splits",required=True);p.add_argument("--original",required=True)
    p.add_argument("--checkpoints",type=Path,required=True);p.add_argument("--classifier",type=Path,required=True)
    p.add_argument("--stats",type=Path,default=Path("results/generation"));p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fid",action="store_true",help="Compute all 12 FID scores; requires torchmetrics[image]")
    p.add_argument("--refit",action="store_true",help="Refit Gaussian stats instead of using archived ones")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);figdir=a.out/"figures";figdir.mkdir()
    x,y,tr,va=dataset(a.data,a.splits)
    classifier=SmallResNet18().to(a.device)
    actual_sha=sha(a.classifier)
    if actual_sha!=CLASSIFIER_SHA:raise ValueError("Use the archived seed-42 classifier checkpoint; SHA mismatch")
    classifier.load_state_dict(torch.load(a.classifier,map_location=a.device,weights_only=True),strict=True);classifier.eval()
    pv=predict(classifier,batch(x[va],"cpu"),a.device)
    valacc=accuracy_score(y[va],pv);valf1=f1_score(y[va],pv,average="macro")
    print("Classifier VAL accuracy/F1:",valacc,valf1)
    metric=None
    if a.fid:
        from torchmetrics.image.fid import FrechetInceptionDistance
        metric=FrechetInceptionDistance(feature=2048,normalize=False,reset_real_features=False).to(a.device)
        for i in range(0,len(tr),32):
            metric.update(torch.from_numpy(x[tr[i:i+32]]).permute(0,3,1,2).to(a.device),real=True)
    targets=np.repeat(np.arange(10),500);records=[];classes=[];predictions=[];fids=[];recon=[]
    original=None
    for name,run in RUNS.items():
        path=Path(a.original) if name=="Original VAE" else a.checkpoints/(run+"_final.pt")
        g=load_vae(path,a.device)
        params=fit(g,x[tr],y[tr],a.device) if a.refit else load_stats(a.stats,name)
        if a.refit:np.savez_compressed(a.out/(run+"_refitted.npz"),**params)
        zs=sample(params)
        fake=decode(g,zs[2],a.device)
        pred=predict(classifier,fake,a.device,quantize=True)
        ok=pred==targets
        records.append({"Generator":name,"Generated Images":5000,"Correct Predictions":int(ok.sum()),"Classifier Agreement (%)":float(ok.mean()*100)})
        for c in range(10):
            mask=targets==c
            classes.append({"Generator":name,"Class":NAMES[c],"Generated Images":500,"Correct Predictions":int(ok[mask].sum()),"Agreement (%)":float(ok[mask].mean()*100)})
        predictions.extend(dict(Generator=name,Sample_Index=i,Intended_Class=int(t),Predicted_Class=int(v),Correct=bool(k)) for i,(t,v,k) in enumerate(zip(targets,pred,ok)))
        recon.append({"Generator":name,"VAL MSE":mse(g,x[va],a.device)})
        visual=[decode(g,z,a.device) for z in sample(params,n=64,seed=42,visual=True)]
        save_image(visual[0],figdir/(run+"_standard.png"),nrow=8)
        save_image(visual[1],figdir/(run+"_fitted.png"),nrow=8)
        class_grid(visual[2],figdir/(run+"_class_conditional.png"),name)
        if name=="Original VAE":
            nearest(torch.cat(visual),x,tr,a.device,figdir).to_csv(a.out/"vae_nearest_neighbors.csv",index=False)
            original=g
        else:
            # Shared fixed validation examples: first image of each class.
            subset=np.array([va[np.flatnonzero(y[va]==c)[0]] for c in range(10)])
            t=batch(x[subset],a.device)
            with torch.inference_mode():
                comp=torch.cat([t,original.decoder(original.encode(t)[0]),g.decoder(g.encode(t)[0])]).cpu()
            save_image(comp,figdir/(run+"_reconstruction_comparison.png"),nrow=10)
        if metric is not None:
            for method,z in zip(("Standard Gaussian","Fitted Gaussian","Class-conditional Gaussian"),zs):
                metric.reset()
                for i in range(0,len(z),32):
                    f=(decode(g,z[i:i+32],a.device)*255).round().to(torch.uint8)
                    metric.update(f.to(a.device),real=False)
                fids.append(dict(Generator=name,Method=method,FID=float(metric.compute().item())))
        print(records[-1],flush=True)
    pd.DataFrame(records).to_csv(a.out/"classifier_agreement.csv",index=False)
    classdf=pd.DataFrame(classes);classdf.to_csv(a.out/"classifier_agreement_per_class.csv",index=False)
    pd.DataFrame(predictions).to_csv(a.out/"classifier_agreement_predictions.csv",index=False)
    pd.DataFrame(recon).to_csv(a.out/"generator_reconstruction_comparison.csv",index=False)
    if fids:pd.DataFrame(fids).to_csv(a.out/"fid.csv",index=False)
    heat=classdf.pivot(index="Class",columns="Generator",values="Agreement (%)").reindex(index=NAMES,columns=list(RUNS))
    fig,ax=plt.subplots(figsize=(11,7));im=ax.imshow(heat,vmin=0,vmax=100,cmap="YlGn",aspect="auto")
    ax.set_xticks(range(4),list(RUNS),rotation=18,ha="right");ax.set_yticks(range(10),NAMES)
    for i in range(10):
        for j in range(4):ax.text(j,i,f"{heat.iloc[i,j]:.1f}",ha="center",va="center",color="white" if heat.iloc[i,j]>65 else "black")
    fig.colorbar(im,ax=ax,label="Agreement (%)");fig.tight_layout();fig.savefig(figdir/"classifier_agreement_heatmap.png",dpi=300);plt.close(fig)
    (a.out/"evaluation.json").write_text(json.dumps(dict(classifier_seed=42,classifier_sha256=actual_sha,validation_accuracy=valacc,validation_macro_f1=valf1,sampling_seed=43,refit=a.refit,fid_computed=a.fid,results=records),indent=2))
if __name__=="__main__":main()

"""Shared generation utilities. Run modules from the existing repository root."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn.utils import spectral_norm
from src.models.vae import VAE

NAMES = ["Basenji","Pug","Grey fox","Brown bear","Weevil","Binoculars","Folding chair","Home theater","Television","Dough"]
RUNS = {
    "Original VAE": "vae_default",
    "VAE-GAN Lambda 20": "vaegan_lambda20_seed42_20261221_020525",
    "VAE-GAN Lambda 5": "vaegan_lambda5_seed42_20261221_022633",
    "VAE-GAN Reduced D LR": "vaegan_lambda20_lrD1e-5_seed42_20261222_190325",
}
CLASSIFIER_SHA = "518ea2137bdafbee66703a7b4bdb4b9dba5964511631a0aceb6dc291d97afb7d"

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            spectral_norm(nn.Conv2d(3,32,4,2,1)), nn.LeakyReLU(.2),
            spectral_norm(nn.Conv2d(32,64,4,2,1)), nn.LeakyReLU(.2),
            spectral_norm(nn.Conv2d(64,128,4,2,1)), nn.LeakyReLU(.2),
            spectral_norm(nn.Conv2d(128,256,4,2,1)), nn.LeakyReLU(.2))
        self.classifier = nn.Sequential(nn.Flatten(),spectral_norm(nn.Linear(256*4*4,1)))
    def forward(self,x):
        return self.classifier(self.features(x)).squeeze(1)

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def dataset(path,splits):
    with np.load(path) as d:
        x,y=d["x"],d["y"].reshape(-1)
    tr,va,te=[np.loadtxt(Path(splits)/f"{k}_idx.txt",dtype=int) for k in ("train","val","test")]
    assert x.shape==(13500,64,64,3) and x.dtype==np.uint8
    assert [len(tr),len(va),len(te)]==[11700,1300,500]
    assert len(np.unique(np.concatenate([tr,va,te])))==13500
    assert np.array_equal(np.unique(y),np.arange(10))
    return x,y,tr,va

def batch(x,device):
    return torch.from_numpy(x).permute(0,3,1,2).float().to(device)/255.

def load_vae(path,device):
    m=VAE(latent_dim=128).to(device)
    m.load_state_dict(torch.load(path,map_location=device,weights_only=True),strict=True)
    return m.eval()

@torch.inference_mode()
def fit(m,x,y,device):
    z=np.concatenate([m.encode(batch(x[i:i+128],device))[0].cpu().numpy() for i in range(0,len(x),128)])
    def cov(a): return np.cov(a,rowvar=False)+1e-5*np.eye(128)
    return dict(mean=z.mean(0),covariance=cov(z),class_means=np.stack([z[y==c].mean(0) for c in range(10)]),class_covariances=np.stack([cov(z[y==c]) for c in range(10)]))

def load_stats(directory,name):
    directory=Path(directory)
    if name=="Original VAE":
        with np.load(directory/"vae_gaussian.npz") as a,np.load(directory/"vae_class_gaussians.npz") as b:
            return dict(mean=a["mean"],covariance=a["covariance"],class_means=b["means"],class_covariances=b["covariances"])
    with np.load(directory/(RUNS[name]+"_gaussians.npz")) as a:
        return {k:a[k] for k in ("mean","covariance","class_means","class_covariances")}

def sample(p,n=5000,seed=43,visual=False):
    rng=np.random.default_rng(seed)
    a=rng.standard_normal((n,128)).astype(np.float32)
    b=rng.multivariate_normal(p["mean"],p["covariance"],size=n).astype(np.float32)
    if visual: rng=np.random.default_rng(seed)
    count=8 if visual else n//10
    c=np.concatenate([rng.multivariate_normal(p["class_means"][j],p["class_covariances"][j],size=count).astype(np.float32) for j in range(10)])
    return a,b,c

@torch.inference_mode()
def decode(m,z,device,bs=64):
    return torch.cat([m.decoder(torch.from_numpy(z[i:i+bs]).to(device)).clamp(0,1).cpu() for i in range(0,len(z),bs)])

@torch.inference_mode()
def mse(m,x,device):
    err=0.
    for i in range(0,len(x),64):
        t=batch(x[i:i+64],device)
        err+=(t-m.decoder(m.encode(t)[0])).square().sum().item()
    return err/x.size

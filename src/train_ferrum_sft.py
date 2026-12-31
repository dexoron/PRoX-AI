#!/usr/bin/env python3
"""Time-bounded batched SFT for PRoXAI. Uses the existing model/training modules."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
import os
import signal
import sys

import numpy as np
import torch

from model import Config, PRoXAI
from training.kernels import configure, attention_backend


ROOT = Path(__file__).resolve().parents[1]


class Data:
    def __init__(self, path, split):
        prefix=path / ("sft_"+split)
        self.tokens=np.memmap(str(prefix)+".bin",dtype=np.uint16,mode="r")
        self.mask=np.memmap(str(prefix)+"_mask.bin",dtype=np.uint8,mode="r")
        self.offset=np.load(str(prefix)+"_idx.npy",allow_pickle=False)
        self.lengths=np.diff(self.offset)-1
        if (len(self.lengths)==0 or self.offset[0]!=0 or self.offset[-1]!=len(self.tokens)
                or len(self.tokens)!=len(self.mask) or self.lengths.min()<8):
            raise ValueError(f"Invalid dataset: {prefix}")
        if self.mask.max()>1:
            raise ValueError("Invalid assistant mask")

    def __len__(self): return len(self.lengths)

    def plan(self, seed, max_tokens, max_samples, selection=None):
        """Each row is a separate conversation. No cross-dialogue attention."""
        rng=np.random.default_rng(seed)
        order=rng.permutation(len(self)) if selection is None else rng.permutation(selection)
        batches=[]
        for start in range(0,len(order),512):
            block=order[start:start+512]
            block=block[np.argsort(self.lengths[block],kind="stable")]
            cur=[]; width=0
            for i in block:
                L=int(self.lengths[i])
                L=((L+15)//16)*16
                if L>max_tokens:
                    raise ValueError("max-micro-tokens is smaller than a sample")
                w=max(width,L)
                if cur and (len(cur)>=max_samples or (len(cur)+1)*w>max_tokens):
                    batches.append(cur); cur=[]; width=0
                cur.append(int(i)); width=max(width,L)
            if cur: batches.append(cur)
        rng.shuffle(batches)
        return batches

    def batch(self, indices, device):
        B=len(indices); L=max(int(self.lengths[i]) for i in indices)
        T=((L+15)//16)*16
        x=np.zeros((B,T),dtype=np.int64)
        y=np.full((B,T),-100,dtype=np.int64)
        real=0
        for row,i in enumerate(indices):
            s,e=map(int,self.offset[i:i+2])
            n=e-s-1
            x[row,:n]=self.tokens[s:e-1]
            y[row,:n]=self.tokens[s+1:e]
            y[row,:n][self.mask[s+1:e]==0]=-100
            real+=n
        labels=y.reshape(-1)
        pos=np.flatnonzero(labels!=-100)
        if not len(pos): raise ValueError("Empty assistant loss batch")
        def to(a): return torch.from_numpy(a).to(device)
        return to(x),to(pos),to(labels[pos].copy()),len(pos),real,B*T


def loss_sum(model, batch, args, device):
    x,pos,labels,*_=batch
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
        # Causal attention cannot see right padding. Only assistant target
        # positions go through the expensive vocabulary projection.
        h=model._encode_hidden(x,targets=labels)
        h=h.reshape(-1,h.shape[-1]).index_select(0,pos)
        return model._loss_sum_chunked(h,labels,args.head_chunk)


@torch.no_grad()
def evaluate(model,data,plan,args,device):
    model.eval()
    total=torch.zeros((),device=device,dtype=torch.float32)
    count=0
    try:
        for indices in plan:
            b=data.batch(indices,device)
            with attention_backend(args.attention):
                total+=loss_sum(model,b,args,device).float()
            count+=b[3]
        return float(total)/count
    finally:
        model.train()


def atomic_save(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    try:
        torch.save(obj,tmp)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def dataset_hash(directory):
    h=hashlib.sha256()
    for path in sorted(directory.glob("sft_*")):
        if path.is_file():
            h.update(path.name.encode())
            with path.open("rb") as f: h.update(hashlib.file_digest(f,"sha256").digest())
    return h.hexdigest()


def load_checkpoint(path):
    # No unsafe pickle fallback.
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init",type=Path,default=ROOT/"checkpoints/ferrum/pretrain-fresh-86THcz/final.pt")
    p.add_argument("--data-dir",type=Path,default=ROOT/"data/ferrum_sft")
    p.add_argument("--out-dir",type=Path,default=ROOT/"checkpoints/ferrum/instruct-v1")
    p.add_argument("--epochs",type=int,default=4,choices=range(1,6))
    p.add_argument("--max-minutes",type=float,default=110)
    p.add_argument("--micro-tokens",type=int,default=4096)
    p.add_argument("--max-samples",type=int,default=16)
    p.add_argument("--grad-accum",type=int,default=4)
    p.add_argument("--lr",type=float,default=5e-5)
    p.add_argument("--weight-decay",type=float,default=.01)
    p.add_argument("--warmup-ratio",type=float,default=.04)
    p.add_argument("--eval-every",type=int,default=250)
    p.add_argument("--eval-samples",type=int,default=256)
    p.add_argument("--save-every",type=int,default=100)
    p.add_argument("--log-every",type=int,default=10)
    p.add_argument("--head-chunk",type=int,default=512)
    p.add_argument("--loss-backend",choices=["chunked","cce","liger"],default="chunked")
    p.add_argument("--attention",choices=["auto","flash","efficient","math","cudnn"],default="auto")
    p.add_argument("--fused-blocks",action="store_true")
    p.add_argument("--repeat-kv",action="store_true")
    p.add_argument("--grad-checkpoint",action="store_true")
    p.add_argument("--seed",type=int,default=1337)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--smoke",action="store_true",help="Run one training update and validation, without saving")
    a=p.parse_args()
    if not 0<a.max_minutes<=120 or min(a.micro_tokens,a.max_samples,a.grad_accum,a.eval_every,a.eval_samples,a.save_every,a.log_every,a.head_chunk)<1 or not 0<=a.warmup_ratio<1 or a.lr<=0:
        p.error("Invalid arguments")
    device=torch.device("cpu" if a.cpu else "cuda")
    if device.type=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if device.type=="cuda" and not torch.cuda.is_bf16_supported():
        p.error("BF16 unavailable on this GPU")
    a.stage="sft"
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    meta=json.loads((a.data_dir/"meta.json").read_text())
    tok_path=ROOT/"data/tokenizer.json"
    if meta["tokenizer_sha256"]!=hashlib.sha256(tok_path.read_bytes()).hexdigest():
        p.error("Tokenizer differs from preparation")
    train,val=Data(a.data_dir,"train"),Data(a.data_dir,"val")
    if train.lengths.max()>1024 or val.lengths.max()>1024:
        p.error("A sample exceeds context")
    if len(train.tokens)>40_000_000:
        p.error("SFT dataset exceeds 40M tokens")
    plan_config={k:getattr(a,k) for k in ("epochs","micro_tokens","max_samples","grad_accum","lr","weight_decay","warmup_ratio","seed","head_chunk","loss_backend","attention","fused_blocks","repeat_kv","grad_checkpoint","cpu","eval_samples")}
    plan_config["dataset_sha256"]=dataset_hash(a.data_dir)
    with a.init.open("rb") as f: plan_config["base_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    a.out_dir.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out_dir/".sft.lock").open("a")
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: p.error("Another SFT process is running in this directory")
    ckpt=a.out_dir/"ckpt.pt"
    resume=load_checkpoint(ckpt) if ckpt.exists() and not a.smoke else None
    if resume is not None and resume.get("sft_plan")!=plan_config:
        p.error("Resume plan differs; restart in a separate --out-dir")
    if resume is None and not a.smoke and (a.out_dir/"final.pt").exists():
        p.error("Existing final model found without resumable ckpt; select new out-dir")
    state=resume if resume is not None else load_checkpoint(a.init)
    cfg=Config(**state["config"])
    if cfg.max_seq_len!=1024 or cfg.vocab_size!=32768:
        p.error("Expected Ferrum ctx=1024, vocab=32768")
    model=PRoXAI(cfg).to(device)
    model.load_state_dict(state["model"],strict=True)
    model.grad_checkpoint=a.grad_checkpoint
    configure(model,a,device)
    optimizer=model.configure_optimizer(a.lr,a.weight_decay,(.9,.95),device.type)
    if resume is not None:
        optimizer.load_state_dict(resume["optimizer"])
        torch.set_rng_state(resume["cpu_rng"])
        if device.type=="cuda" and resume.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(resume["cuda_rng"],device)
    plans=[train.plan(a.seed+i,a.micro_tokens,a.max_samples) for i in range(a.epochs)]
    vp=np.random.default_rng(a.seed+999).choice(len(val),min(len(val),a.eval_samples),replace=False)
    val_plan=val.plan(a.seed+999,a.micro_tokens,a.max_samples,vp)
    total=sum(math.ceil(len(plan)/a.grad_accum) for plan in plans)
    warm=max(1,math.ceil(total*a.warmup_ratio))
    step=int(resume["step"]) if resume else 0
    epoch=int(resume["epoch"]) if resume else 0
    cursor=int(resume["cursor"]) if resume else 0
    real_total=int(resume.get("real_tokens",0)) if resume else 0
    sup_total=int(resume.get("supervised_tokens",0)) if resume else 0
    prior_elapsed=float(resume.get("elapsed_seconds",0)) if resume else 0
    best=float(resume.get("best_val",math.inf)) if resume else math.inf
    del state,resume
    if device.type=="cuda": torch.cuda.empty_cache()
    started=time.monotonic()
    interrupted=False
    def request_stop(*_):
        nonlocal interrupted
        interrupted=True
    signal.signal(signal.SIGINT,request_stop)
    signal.signal(signal.SIGTERM,request_stop)
    def elapsed(): return prior_elapsed+time.monotonic()-started
    log_file=(a.out_dir/"log.txt")
    def log(s):
        print(s,flush=True)
        if not a.smoke:
            with log_file.open("a") as f:f.write(s+"\n")
    def payload(optimizer_state=False):
        result=dict(model=model.state_dict(),config=cfg.to_dict(),stage="sft",
                    model_name="Dexoron Ferrum Code Instruct",step=step,total_steps=total,
                    epoch=epoch,cursor=cursor,real_tokens=real_total,supervised_tokens=sup_total,
                    elapsed_seconds=elapsed(),best_val=best,sft_plan=plan_config)
        if optimizer_state:
            result.update(optimizer=optimizer.state_dict(),cpu_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None)
        return result
    def save():
        if not a.smoke: atomic_save(ckpt,payload(True))
    def fallback(exc):
        if isinstance(exc,torch.cuda.OutOfMemoryError) or (a.loss_backend=="chunked" and not a.fused_blocks and a.attention=="auto" and not a.repeat_kv):
            raise exc
        log(f"Optional kernel failed ({type(exc).__name__}: {exc}); using chunked eager.")
        optimizer.zero_grad(set_to_none=True)
        a.loss_backend="chunked"; a.fused_blocks=False; a.attention="auto"; a.repeat_kv=False
        configure(model,a,device)
    def validate(select=True):
        nonlocal best
        try:
            value=evaluate(model,val,val_plan,a,device)
        except (RuntimeError,ImportError,AttributeError) as exc:
            fallback(exc)
            value=evaluate(model,val,val_plan,a,device)
        log(f"step {step} val_loss {value:.4f}")
        if select and value<best:
            best=value
            if not a.smoke: atomic_save(a.out_dir/"best.pt",payload())
        return value
    def final():
        if a.smoke: return
        save()
        atomic_save(a.out_dir/"final.pt",payload())
        log(f"Saved final.pt at step {step}/{total}; best.pt is lowest measured validation loss.")
    log(f"stage=sft params={model.num_params()/1e6:.1f}M seq=1024 loss={a.loss_backend} train_tokens={len(train.tokens):,} epochs={a.epochs} steps={step}->{total} time_limit={a.max_minutes:g}min")
    if step==0 and not a.smoke:
        validate(select=False)
    model.train()
    last_log=time.monotonic(); tokens_since=0; padded_since=0
    stop=False
    while epoch<a.epochs and not stop:
        plan=plans[epoch]
        while cursor<len(plan):
            if interrupted or elapsed()>=a.max_minutes*60-45:
                stop=True; break
            group=plan[cursor:cursor+a.grad_accum]
            batches=[train.batch(indices,device) for indices in group]
            count=sum(b[3] for b in batches)
            scale=min(1.,(step+1)/warm)
            if step>=warm:scale=.1+.9*.5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
            for pg in optimizer.param_groups: pg["lr"]=a.lr*scale
            def backward():
                l=torch.zeros((),device=device)
                for b in batches:
                    with attention_backend(a.attention):
                        ls=loss_sum(model,b,a,device)
                    (ls/count).backward()
                    l+=ls.detach().float()
                return l/count
            optimizer.zero_grad(set_to_none=True)
            try:
                loss=backward()
            except (RuntimeError,ImportError,AttributeError) as exc:
                fallback(exc)
                if device.type=="cuda": torch.cuda.empty_cache()
                loss=backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            step+=1; cursor+=len(group)
            real=sum(b[4] for b in batches); padded=sum(b[5] for b in batches)
            real_total+=real; sup_total+=count; tokens_since+=real; padded_since+=padded
            del batches
            if step%a.log_every==0 or a.smoke or step==total:
                loss_value=float(loss)
                duration=max(time.monotonic()-last_log,1e-9)
                rate=tokens_since/duration
                log(f"step {step}/{total} loss {loss_value:.4f} lr {a.lr*scale:.2e} norm {float(norm):.2f} {rate/1000:.1f}k tok/s eta {(total-step)*real/max(rate,1)/3600:.2f}h | epoch {epoch+1}/{a.epochs} | real={real_total:,} supervised={sup_total:,} padded={padded_since:,} time={elapsed()/60:.1f}min")
                last_log=time.monotonic(); tokens_since=padded_since=0
            if a.smoke:
                validate(); log("Smoke test passed (no checkpoint written)."); return
            if step%a.eval_every==0 and elapsed()<a.max_minutes*60-90:
                validate()
                last_log=time.monotonic(); tokens_since=padded_since=0
            if step%a.save_every==0:
                save()
                log(f"checkpoint saved (step {step}): {ckpt}")
                last_log=time.monotonic(); tokens_since=padded_since=0
        if cursor==len(plan):
            epoch+=1;cursor=0
            if elapsed()<a.max_minutes*60-90:validate()
            snap=a.out_dir/"snapshots"/f"epoch_{epoch:02d}_step_{step:08d}.pt"
            snap.parent.mkdir(exist_ok=True)
            atomic_save(snap,payload())
            save()
            log(f"epoch {epoch}/{a.epochs} completed: {snap}")
            last_log=time.monotonic();tokens_since=padded_since=0
    if step and elapsed()<a.max_minutes*60-45 and cursor!=0:
        validate()
    if step==0:
        raise SystemExit("No optimizer update completed; no instruct checkpoint published.")
    final()
    log(f"Completed epochs={epoch}/{a.epochs}, real tokens={real_total:,}, elapsed={elapsed()/60:.1f}min. {('Stopped by time/interrupt.' if stop else 'Finished.')}")


if __name__=="__main__":
    main()

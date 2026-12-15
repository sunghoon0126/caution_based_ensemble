"""A1/B2 feature pipeline. Resume at question boundaries; no lambda/normalization sweep."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from ensemble.evaluation.baseline6.common import groups, digest
from ensemble.evaluation.baseline6.run_last_layer_sweep import features, matches
from ensemble.evaluation.baseline6.reward_model_adapter import RewardModelAdapter

N=512
P=1000
DATASETS=("gsm8k","logiqa2")
RM="OpenAssistant/reward-model-deberta-v3-large-v2"
SETTINGS=dict(backend="pair",dtype="float32",revision="main",max_length=512)
LRS=(1e-8,1e-7,1e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2)
SMALL=LRS[:4]
NS=tuple(2**i for i in range(10))


def jsonwrite(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def npzwrite(path,**kw):
    tmp=path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez(f,**kw)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def info(p):
    p=Path(p).expanduser().resolve()
    s=p.stat()
    return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns)


def outdir(root,dataset):
    return root/dataset/"trial1"


def load(root):
    c=json.loads((root/"manifest.json").read_text())
    for spec in c["sources"].values():
        for key in ("source","reference"):
            if info(spec[key]["path"])!=spec[key]:
                raise ValueError("Source changed: "+spec[key]["path"])
    return c


def sha(row):
    h=hashlib.sha256(row["response"].encode("utf-8")).hexdigest()
    if row.get("response_sha256") not in (None,h):
        raise ValueError("Invalid response hash")
    return h


def paired(c,dataset):
    s=c["sources"][dataset]
    src=groups(s["source"]["path"],N)
    same=s["source"]["path"]==s["reference"]["path"]
    ref=None if same else groups(s["reference"]["path"],N)
    try:
        for p in range(P):
            rows=next(src,None)
            if rows is None:
                raise ValueError(f"Missing source question {dataset}:{p}")
            if any(r["dataset"]!=dataset or r["split"]!="test" or int(r["trial_id"])!=1
                   or int(r["dataset_index"])!=p or r["correct"] not in (0,1)
                   or r["prompt"]!=rows[0]["prompt"] for r in rows):
                raise ValueError(f"Invalid source group {dataset}:{p}")
            rr=rows if same else (next(ref,None) if p<s["reference_problems"] else None)
            if p<s["reference_problems"]:
                if rr is None: raise ValueError("Missing reference group")
                for a,b in zip(rows,rr):
                    for k in ("dataset","split","trial_id","dataset_index","instance_id","sample_index","candidate_id","correct","prompt"):
                        if a[k]!=b[k]: raise ValueError(f"Alignment mismatch {dataset}:{p}:{k}")
                    if sha(a)!=sha(b): raise ValueError("Response mismatch")
                    if b.get("reward_model_path")!=RM or b.get("reward_scoring_config")!=SETTINGS:
                        raise ValueError("Reference scoring settings mismatch")
                    if not math.isfinite(float(b["reward_model_score"])): raise ValueError("Invalid reward")
            yield p,rows,rr
        if next(src,None) is not None or (ref is not None and next(ref,None) is not None):
            raise ValueError("Unexpected extra questions")
    finally:
        src.close()
        if ref is not None: ref.close()


def fingerprint(rows,rr):
    return digest({"source":rows,"reference":rr})


def read(path,rows,rr,full=False):
    with np.load(path,allow_pickle=False) as z:
        if z["fingerprint"].item()!=fingerprint(rows,rr):
            raise ValueError("Checkpoint source mismatch: "+str(path))
        if not np.array_equal(z["ids"],[r["candidate_id"] for r in rows]):
            raise ValueError("Checkpoint candidate mismatch")
        a={k:z[k] for k in ("r","forward","A","B","revision")}
        for k in ("r","forward","A","B"):
            if a[k].shape!=(N,) or not np.isfinite(a[k]).all(): raise ValueError("Invalid checkpoint "+k)
        if np.any(a["A"]<1) or np.any(a["B"]<0): raise ValueError("Invalid statistics")
        if rr is not None and not np.array_equal(a["r"],[float(r["reward_model_score"]) for r in rr]):
            raise ValueError("Checkpoint reference score mismatch")
        if full: a["h"]=z["h"]
        return a


def worker(args):
    import torch
    c=load(args.output_dir)
    dataset,rank=args.dataset,args.rank
    out=outdir(args.output_dir,dataset)
    (out/"features").mkdir(parents=True,exist_ok=True)
    done=new=inflight=0
    started=time.monotonic()
    adapter=head=None
    revision=None
    def progress(status):
        rate=new/max(time.monotonic()-started,1e-9)
        jsonwrite(out/f"progress_{rank}.json",dict(done=done,new=new,inflight=inflight,
            rate=rate,eta=max(0,P*N//2-done-inflight)/rate if rate else None,status=status))
    progress("starting")
    try:
        for p,rows,rr in paired(c,dataset):
            if p%2!=rank: continue
            path=out/"features"/f"question_{p:04d}.npz"
            if path.exists():
                saved=read(path,rows,rr)
                rev=str(saved["revision"].item())
                if revision is not None and rev!=revision: raise ValueError("Mixed model revisions")
                revision=rev
                done+=N
                progress("resuming")
                continue
            if adapter is None:
                adapter=RewardModelAdapter(RM,"cuda:0","float32","auto","main",512)
                head=adapter.model.classifier
                if (adapter.settings!=SETTINGS or adapter.model.config.model_type!="deberta-v2"
                    or not isinstance(head,torch.nn.Linear) or head.in_features!=1024
                    or head.out_features!=1 or head.bias is None or head.weight.dtype!=torch.float32):
                    raise ValueError("Unexpected classifier")
                adapter.model.eval().requires_grad_(False)
                rev=str(getattr(adapter.model.config,"_commit_hash",None) or "")
                if revision is not None and rev!=revision: raise ValueError("Model revision changed")
                revision=rev
                wp=out/f"classifier_rank_{rank}.npz"
                w=head.weight.detach().cpu().numpy()
                b=head.bias.detach().cpu().numpy()
                if wp.exists():
                    with np.load(wp,allow_pickle=False) as z:
                        if z["revision"].item()!=rev or not np.array_equal(z["w"],w) or not np.array_equal(z["b"],b):
                            raise ValueError("Head changed")
                else: npzwrite(wp,w=w,b=b,revision=np.array(rev))
            if rr is not None and any(r.get("reward_model_revision") and r["reward_model_revision"]!=revision for r in rr):
                raise ValueError("Original checkpoint revision mismatch")
            hs=[]; rs=[]
            for j in range(0,N,c["batch_size"]):
                chunk=rows[j:j+c["batch_size"]]
                y,_,h=features(adapter,head,chunk)
                refchunk=rr[j:j+len(chunk)] if rr is not None else None
                if refchunk is not None and not matches(refchunk,y):
                    yy=[]; hh=[]
                    for row,refrow in zip(chunk,refchunk):
                        v,_,hv=features(adapter,head,[row])
                        if not matches([refrow],v): raise ValueError("Reward mismatch: "+row["candidate_id"])
                        yy.append(v[0]); hh.append(hv.cpu().numpy()[0].copy())
                    y=np.asarray(yy); hnp=np.stack(hh)
                else: hnp=h.cpu().numpy().copy()
                del h
                hs.append(hnp); rs.extend(y.tolist())
                new+=len(chunk); inflight=j+len(chunk)
                if inflight%32==0 or inflight==N: progress("extracting")
            h=np.concatenate(hs).astype(np.float32,copy=False)
            forward=np.asarray(rs,dtype=np.float64)
            r=np.asarray([float(x["reward_model_score"]) for x in rr]) if rr is not None else forward.copy()
            v=np.column_stack((h.astype(np.float64),np.ones(N)))
            g=v@v.T
            A=np.diag(g).copy()
            B=np.einsum("ij,ij->i",g,g)
            if not all(np.isfinite(x).all() for x in (h,forward,r,A,B)): raise ValueError("Nonfinite features")
            npzwrite(path,h=h,r=r,forward=forward,A=A,B=B,
                ids=np.array([x["candidate_id"] for x in rows]),
                revision=np.array(revision),fingerprint=np.array(fingerprint(rows,rr)))
            done+=N; inflight=0; progress("extracting")
            print(f"{dataset} rank={rank}: {done}/{P*N//2}, question={p}",flush=True)
        if done!=P*N//2: raise ValueError("Incomplete extraction")
        progress("complete")
    except BaseException:
        progress("failed")
        raise


def b2(r,d,A,B,lr,k,alpha=1.,beta=1.):
    if k==1: return lr*alpha*(r-d)*A
    if k==2: return lr*alpha*(r-d)*(2*A-lr*(B+alpha*A*A+beta*A))
    raise ValueError("B2 supports 1 or 2 steps")


def verify(z,w,dataset,p):
    import torch
    x=torch.from_numpy(np.column_stack((z["h"].astype(np.float64),np.ones(N))))
    theta0=torch.from_numpy(np.r_[w["w"].reshape(-1),w["b"]].astype(np.float64))
    r=x@theta0; d=float(r.min())
    result=[]
    for j in sorted(set((0,N//2,int(r.argmin()),int(r.argmax())))):
        a=float(x[j]@x[j]); b=float(((x@x[j])**2).sum())
        if not np.isclose(a,z["A"][j],rtol=1e-10) or not np.isclose(b,z["B"][j],rtol=1e-10):
            raise ValueError("A/B verification failed")
        for lr in SMALL:
            for alpha,beta in ((1.,0.),(1.,1.),(.1,100.),(10.,.01)):
                theta=theta0.clone().requires_grad_(True)
                opt=torch.optim.SGD([theta],lr=lr)
                for k in (1,2):
                    opt.zero_grad(set_to_none=True)
                    y=x@theta
                    loss=.5*((y-r).square().sum()+alpha*(y[j]-d).square()+beta*(theta-theta0).square().sum())
                    loss.backward(); opt.step()
                    actual=float((r[j]-x[j]@theta).detach())
                    expected=float(b2(float(r[j]),d,a,b,lr,k,alpha,beta))
                    if not math.isclose(actual,expected,rel_tol=1e-7,abs_tol=2e-11):
                        raise ValueError(f"SGD mismatch: {actual} vs {expected}")
                    result.append(dict(dataset=dataset,question=p,candidate=j,lr=lr,step=k,
                        alpha=alpha,beta=beta,explicit=actual,analytic=expected,error=abs(actual-expected)))
    return result


def csvwrite(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def evaluate(out,r,t,A,B,mode):
    d=r.min(axis=1,keepdims=True)
    idx=np.arange(P); curves=[]; summary=[]; stats=[]
    arms=[("vanilla",0.,0)]+[(f"step{k}_lr{lr:g}",lr,k)
        for lr in (LRS if mode=="A1" else SMALL) for k in ((1,2,4,8,16) if mode=="A1" else (1,2))]
    for method,lr,k in arms:
        penalty=np.zeros_like(r) if k==0 else ((r-d)*(1-(1-lr*A)**k) if mode=="A1" else b2(r,d,A,B,lr,k))
        score=r-penalty
        pts=[]
        for n in NS:
            old=np.argmax(r[:,:n],axis=1); new=np.argmax(score[:,:n],axis=1)
            v=t[idx,old]; u=t[idx,new]
            row=dict(method=method,learning_rate=lr,steps=k,N=n,num_problems=P,accuracy_percent=100*float(u.mean()),
                delta_vs_vanilla_pp=100*float((u.astype(int)-v.astype(int)).mean()),
                flip_rate_percent=100*float((old!=new).mean()),I_to_C=int((~v&u).sum()),C_to_I=int((v&~u).sum()))
            pts.append(row); curves.append(row)
        peak=max(pts,key=lambda z:z["accuracy_percent"]); last=pts[-1]
        summary.append(dict(method=method,learning_rate=lr,steps=k,peak_n=peak["N"],
            peak_accuracy_percent=peak["accuracy_percent"],final_n=N,final_accuracy_percent=last["accuracy_percent"],
            degradation_pp=peak["accuracy_percent"]-last["accuracy_percent"],final_delta_pp=last["delta_vs_vanilla_pp"]))
        if k:
            top=np.argsort(-r,axis=1,kind="stable")[:,:16]
            for scope,pp,tt in (("all",penalty,t),("top16_original",np.take_along_axis(penalty,top,1),np.take_along_axis(t,top,1))):
                good,bad=pp[tt],pp[~tt]
                mc=float(good.mean()) if len(good) else float("nan")
                mi=float(bad.mean()) if len(bad) else float("nan")
                stats.append(dict(scope=scope,method=method,learning_rate=lr,steps=k,mean_correct=mc,mean_incorrect=mi,
                    delta_incorrect_minus_correct=mi-mc,negative_fraction=float((pp<0).mean())))
    csvwrite(out/"curves.csv",curves); csvwrite(out/"summary.csv",summary); csvwrite(out/"penalty_by_lr_step.csv",stats)
    csvwrite(out/"random_oracle.csv",[dict(N=n,random_accuracy_percent=float(t[:,:n].mean()*100),
        oracle_accuracy_percent=float(t[:,:n].any(1).mean()*100)) for n in NS])
    if mode=="A1":
        csvwrite(out/"stability.csv",[dict(learning_rate=lr,effective_lr_max=float((lr*A).max()),
            overshoot_fraction=float((lr*A>1).mean()),unstable_fraction=float((lr*A>=2).mean())) for lr in LRS])
    else:
        bound=A.sum(1,keepdims=True)+A+1
        csvwrite(out/"stability_bound.csv",[dict(learning_rate=lr,max_lr_hessian_upper_bound=float((lr*bound).max()),
            fraction_bound_ge_2=float((lr*bound>=2).mean())) for lr in SMALL])
    jsonwrite(out/"evaluation_config.json",dict(mode=mode,dummy="question_min",alpha=1 if mode=="B2" else None,
        beta=1 if mode=="B2" else None,selection="r_minus_penalty",lambda_sweep=False,normalization=False,
        anchor="all_512_including_target" if mode=="B2" else None))
    print(mode,sorted(summary,key=lambda x:-x["final_accuracy_percent"])[:3],flush=True)


def finalize(args):
    c=load(args.output_dir)
    for dataset in DATASETS:
        out=outdir(args.output_dir,dataset)
        weights=[]
        for rank in (0,1):
            with np.load(out/f"classifier_rank_{rank}.npz",allow_pickle=False) as z:
                weights.append({k:z[k] for k in ("w","b","revision")})
        if any(not np.array_equal(weights[0][k],weights[1][k]) for k in weights[0]): raise ValueError("Worker heads differ")
        revision=str(weights[0]["revision"].item())
        rr=[]; aa=[]; bb=[]; tt=[]; checks=[]
        export=out/"questions_full.jsonl.gz"; tmp=export.with_suffix(".gz.tmp")
        with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=4) as f:
            for p,rows,ref in paired(c,dataset):
                z=read(out/"features"/f"question_{p:04d}.npz",rows,ref,p<2)
                if z["revision"].item()!=revision: raise ValueError("Mixed revision")
                r,A,B=z["r"],z["A"],z["B"]
                t=np.asarray([bool(x["correct"]) for x in rows])
                rr.append(r); aa.append(A); bb.append(B); tt.append(t)
                if p<2: checks.extend(verify(z,weights[0],dataset,p))
                q=dict(dataset=dataset,split="test",trial_id=1,dataset_index=p,instance_id=rows[0]["instance_id"],
                    prompt=rows[0]["prompt"],dummy_reward=float(r.min()),responses=[])
                for key in ("ground_truth","gold_answer","reference_answer"):
                    if key in rows[0]: q[key]=rows[0][key]
                for i,row in enumerate(rows):
                    q["responses"].append(dict(candidate_id=row["candidate_id"],sample_index=i,response=row["response"],
                        response_sha256=sha(row),correct=bool(t[i]),reward=float(r[i]),forward_reward=float(z["forward"][i]),
                        A=float(A[i]),B=float(B[i])))
                f.write(json.dumps(q,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
                if (p+1)%50==0: print(f"{dataset} export {p+1}/{P}",flush=True)
        tmp.replace(export)
        csvwrite(out/"verification"/"b2_sgd.csv",checks)
        r,A,B,t=map(np.stack,(rr,aa,bb,tt))
        evaluate(out/"a1_evaluation",r,t,A,B,"A1")
        evaluate(out/"b2_initial_evaluation",r,t,A,B,"B2")
        jsonwrite(out/"export_manifest.json",dict(dataset=dataset,trial_id=1,questions=P,candidates=N,model=RM,
            revision=revision,scoring=SETTINGS,reference_problems=c["sources"][dataset]["reference_problems"],
            reward_source="reference_when_available_else_forward",global_min_reward=float(r.min()),
            A="augmented squared norm",B="sum squared Gram row, all 512 including target",
            b2_initial_alpha=1,b2_initial_beta=1,verification_max_error=max(x["error"] for x in checks),
            lambda_sweep=False,normalization=False))


def launch(args):
    subprocess.run(["nvidia-smi","-L"],check=True)
    gpus=args.gpus.split(",")
    if len(gpus)!=4 or len(set(gpus))!=4 or not all(g.isdigit() for g in gpus): raise ValueError("Four distinct GPUs required")
    root=args.output_dir; root.mkdir(parents=True,exist_ok=True)
    c=dict(version=1,problems=P,candidates=N,batch_size=args.batch_size,model=RM,scoring=SETTINGS,
        sources={"gsm8k":dict(source=info(args.gsm8k_original),reference=info(args.gsm8k_original),reference_problems=P),
                 "logiqa2":dict(source=info(args.logiqa2_generated),reference=info(args.logiqa2_reference),reference_problems=500)},
        objective="half_sum_preservation_plus_half_alpha_dummy_plus_half_beta_l2",
        anchors="all_512_including_target",lambda_sweep=False,normalization=False)
    mp=root/"manifest.json"
    if mp.exists() and load(root)!=c: raise ValueError("Manifest changed")
    if not mp.exists(): jsonwrite(mp,c)
    jobs=[]; logs=[]
    try:
        for i,gpu in enumerate(gpus):
            dataset=DATASETS[i//2]; rank=i%2
            out=outdir(root,dataset); out.mkdir(parents=True,exist_ok=True)
            (out/f"progress_{rank}.json").unlink(missing_ok=True)
            log=(out/f"gpu_rank_{rank}.log").open("a",buffering=1); logs.append(log)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
            proc=subprocess.Popen([sys.executable,"-u","-m","ensemble.evaluation.baseline6.run_b2_feature_pipeline",
                "worker","--output-dir",str(root),"--dataset",dataset,"--rank",str(rank)],
                env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append((gpu,dataset,rank,proc))
        while True:
            lines=[]; total=0
            for gpu,dataset,rank,proc in jobs:
                f=outdir(root,dataset)/f"progress_{rank}.json"
                q=json.loads(f.read_text()) if f.exists() else {}
                done=q.get("done",0); total+=done; pct=done/(P*N//2)
                eta=q.get("eta"); et=f"{eta/3600:.2f}h" if eta is not None else "--"
                lines.append(f"GPU {gpu} {dataset} rank={rank} {pct:.2%} {done:,}/{P*N//2:,} "
                    f"inflight={q.get('inflight',0)} new={q.get('new',0):,} {q.get('rate',0):.2f}/s ETA={et} "
                    f"{q.get('status','starting')} exit={proc.poll()}")
            lines.append(f"TOTAL persisted: {total:,}/{2*P*N:,}")
            if sys.stdout.isatty(): sys.stdout.write("\x1b[2J\x1b[H")
            print("\n".join(lines),flush=True)
            if any(p.poll() not in (None,0) for _,_,_,p in jobs): raise RuntimeError("Worker failed; check logs")
            if all(p.poll() is not None for _,_,_,p in jobs): break
            time.sleep(2 if sys.stdout.isatty() else 30)
    finally:
        for _,_,_,p in jobs:
            if p.poll() is None: os.killpg(p.pid,signal.SIGTERM)
        for _,_,_,p in jobs: p.wait()
        for f in logs: f.close()
    finalize(args)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("launch","worker","finalize"))
    p.add_argument("--output-dir",type=Path,required=True)
    for name in ("gsm8k-original","logiqa2-generated","logiqa2-reference"): p.add_argument("--"+name,type=Path)
    p.add_argument("--gpus",default="0,1,2,3")
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--dataset",choices=DATASETS)
    p.add_argument("--rank",type=int,choices=(0,1))
    a=p.parse_args(); a.output_dir=a.output_dir.expanduser().resolve()
    if a.mode=="launch" and (a.batch_size<1 or not all((a.gsm8k_original,a.logiqa2_generated,a.logiqa2_reference))): p.error("Missing launch inputs")
    if a.mode=="worker" and (a.dataset is None or a.rank is None): p.error("Missing worker arguments")
    {"launch":launch,"worker":worker,"finalize":finalize}[a.mode](a)


if __name__=="__main__":
    main()

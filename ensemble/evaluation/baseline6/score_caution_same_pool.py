"""Score exact Baseline6 GSM8K candidates with the existing Caution predictor.
Run from Caution with PYTHONPATH containing both repositories.
No training, normalization or lambda sweep. Strict prefix resume.
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import signal
import subprocess
import sys
import time
import fcntl
from pathlib import Path

from ensemble.evaluation.baseline6.common import ResumeWriter, groups, digest

N = 512
P = 1000
RM = "OpenAssistant/reward-model-deberta-v3-large-v2"
LOAD = dict(reward_model_path=RM, target_layers=10, predictor_layers=10,
            rnd_weight=0.2, exact_architecture=False,
            embedding_strategy="shared_trainable", use_projection=True)


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_hash(row):
    h = hashlib.sha256(row["response"].encode("utf-8")).hexdigest()
    if h != row["response_sha256"]:
        raise ValueError("Response hash mismatch: " + row["candidate_id"])
    return h


def finite(v):
    v = float(v)
    if not math.isfinite(v):
        raise ValueError("Nonfinite score")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--predictor", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="One question, separate output directory")
    p.add_argument("--launch", action="store_true", help="Launch four independent GPU workers")
    p.add_argument("--merge-only", action="store_true", help="Validate and merge four completed workers")
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--wait-for-free", action="store_true")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    a = p.parse_args()
    if a.launch or a.merge_only:
        if a.smoke or (a.launch and a.merge_only) or a.rank != 0 or a.world_size != 1:
            p.error("Invalid controller arguments")
        if a.batch_size < 1:
            p.error("Positive batch size required")
        controller(a)
        return
    if a.world_size not in (1,4) or not 0 <= a.rank < a.world_size:
        p.error("Invalid worker rank or world size")
    if a.smoke and a.world_size != 1:
        p.error("Smoke requires one worker")
    if a.batch_size < 1:
        p.error("Positive batch size required")
    import torch
    from pessimism.models.rnd_reward_model import load_rnd_reward_model
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    a.original = a.original.resolve()
    a.predictor = a.predictor.resolve()
    a.output_dir = a.output_dir.resolve()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = a.predictor / "rnd_predictor.pt"
    config_file = a.predictor / "rnd_config.json"
    if not checkpoint.is_file() or not config_file.is_file():
        raise FileNotFoundError("Missing existing Caution predictor or config")
    saved = json.loads(config_file.read_text())
    for k, v in LOAD.items():
        if k != "reward_model_path" and k in saved and saved[k] != v:
            raise ValueError(f"Predictor config mismatch {k}: {saved[k]} != {v}")
    q_start = P*a.rank//a.world_size
    q_end = P*(a.rank+1)//a.world_size if not a.smoke else 1
    config = dict(version=1, source=str(a.original),
                  source_size=a.original.stat().st_size,
                  source_mtime_ns=a.original.stat().st_mtime_ns,
                  predictor=str(a.predictor), predictor_sha256=sha_file(checkpoint),
                  predictor_config=saved, loader=LOAD, batch_size=a.batch_size,
                  dataset="gsm8k", split="test", trial_id=1,
                  questions=q_end-q_start, candidates=N,
                  normalization=False, lambda_sweep=False,
                  rnd_score_convention="negative_uncertainty")
    if a.world_size > 1:
        config.update(rank=a.rank, world_size=a.world_size, q_start=q_start, q_end=q_end)
    mf = a.output_dir / "manifest.json"
    if mf.exists():
        if json.loads(mf.read_text()) != config:
            raise ValueError("Manifest changed; use a different output directory")
    else:
        mf.write_text(json.dumps(config, indent=2, allow_nan=False))
    path = a.output_dir / "caution_scores.jsonl"
    writer = ResumeWriter(path, config)
    context = {"scoring": "existing_caution_batch_score"}
    model = None
    done = new = seen = 0
    started = time.monotonic()
    total = config["questions"] * N
    progress_path = a.output_dir / "progress.json"
    def progress(status):
        rate = new / max(time.monotonic()-started, 1e-9)
        atomic_json(progress_path, dict(done=done, new=new, total=total, rate=rate,
            eta=(total-done)/rate if rate else None, status=status))
    progress("starting")
    it = groups(a.original, N)
    try:
        for q, rows in enumerate(it):
            if q < q_start:
                continue
            if q >= q_end:
                if q_end == P and not a.smoke:
                    raise ValueError("Unexpected extra questions")
                break
            seen += 1
            for i, row in enumerate(rows):
                if (row["dataset"] != "gsm8k" or row["split"] != "test"
                    or int(row["trial_id"]) != 1 or int(row["dataset_index"]) != q
                    or int(row["sample_index"]) != i or row["correct"] not in (0,1)
                    or row.get("reward_model_path") != RM):
                    raise ValueError("Unexpected source identity or reward model")
                source_hash(row)
            for j in range(0, N, a.batch_size):
                pending = []
                for row in rows[j:j+a.batch_size]:
                    complete, prov = writer.completed(row, context)
                    if complete:
                        done += 1
                    else:
                        pending.append((row, prov))
                if pending:
                    if model is None:
                        print("Caution loader:", inspect.signature(load_rnd_reward_model), flush=True)
                        model = load_rnd_reward_model(**LOAD, rnd_model_path=str(a.predictor), device="cuda")
                        if callable(getattr(model, "eval", None)):
                            model.eval()
                        print("Caution batch_score:", inspect.signature(model.batch_score), flush=True)
                    batch = [r for r, _ in pending]
                    with torch.no_grad():
                        scores = model.batch_score(prompts=[r["prompt"] for r in batch],
                            responses=[r["response"] for r in batch], batch_size=a.batch_size)
                    if not isinstance(scores, (list,tuple)) or len(scores) != len(batch):
                        raise ValueError("Unexpected batch_score return schema")
                    for (row, prov), score in zip(pending, scores):
                        original = finite(row["reward_model_score"])
                        rm = finite(score["reward_score"])
                        rnd = finite(score["rnd_score"])
                        if rnd > 1e-7:
                            raise ValueError("Positive rnd_score: check uncertainty convention")
                        result = {k: row[k] for k in ("dataset","split","trial_id","dataset_index",
                            "instance_id","sample_index","candidate_id","correct","response_sha256")}
                        result.update(prov, finite=True, reward_after=original,
                            reward_model_score=original, caution_reward_score=rm,
                            rnd_score=rnd, caution_uncertainty=-rnd,
                            reward_abs_diff=abs(original-rm))
                        if "combined_score" in score:
                            result["caution_native_combined_score"] = finite(score["combined_score"])
                        writer.write(result)
                        done += 1
                        new += 1
                if done % 64 == 0 or done == total:
                    progress("scoring")
                if done % 512 == 0 or done == total:
                    rate = new / max(time.monotonic()-started, 1e-9)
                    eta = (total-done)/rate/3600 if rate else float("inf")
                    print(f"{done:,}/{total:,} ({100*done/total:.2f}%) new={new:,} "
                          f"resumed={done-new:,} {rate:.2f}/s ETA={eta:.2f}h", flush=True)
        writer.finish()
        if seen != config["questions"] or done != total:
            raise ValueError("Incomplete source/output")
    except BaseException:
        progress("failed")
        raise
    finally:
        it.close()
        writer.close()
    # Validate the completed score file including resumed rows.
    count = 0
    sumerr = maxerr = 0.
    errors_over_tol = 0
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            u = finite(r["caution_uncertainty"])
            if u != -finite(r["rnd_score"]):
                raise ValueError("Uncertainty sign mismatch")
            err = finite(r["reward_abs_diff"])
            count += 1
            sumerr += err
            maxerr = max(maxerr, err)
            if not math.isclose(r["reward_model_score"],r["caution_reward_score"],
                                rel_tol=1e-4,abs_tol=1e-4):
                errors_over_tol += 1
    if count != total:
        raise ValueError("Output count mismatch")
    report = dict(candidates=count, mean_rm_absolute_difference=sumerr/count,
                  max_rm_absolute_difference=maxerr,
                  rm_mismatches_at_1e_4=errors_over_tol,
                  original_reward_preserved=True, normalization=False,
                  lambda_sweep=False)
    (a.output_dir/"summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    progress("complete")


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)


def merge(a, root):
    """Revalidate exact source alignment, provenance and scores, then atomic merge."""
    from itertools import zip_longest
    manifests = [json.loads((root/f"rank_{i}"/"manifest.json").read_text()) for i in range(4)]
    excluded = {"rank","q_start","q_end"}
    common = {k:v for k,v in manifests[0].items() if k not in excluded}
    for i,m in enumerate(manifests):
        if ({k:v for k,v in m.items() if k not in excluded} != common
            or m["rank"] != i or m["world_size"] != 4
            or m["q_start"] != i*250 or m["q_end"] != (i+1)*250 or m["questions"] != 250):
            raise ValueError("Worker manifest mismatch")
        summary = json.loads((root/f"rank_{i}"/"summary.json").read_text())
        if summary["candidates"] != 128000:
            raise ValueError("Incomplete worker")
    if (str(a.original.resolve()) != common["source"]
        or a.original.stat().st_size != common["source_size"]
        or a.original.stat().st_mtime_ns != common["source_mtime_ns"]
        or str(a.predictor.resolve()) != common["predictor"]
        or sha_file(a.predictor/"rnd_predictor.pt") != common["predictor_sha256"]
        or a.batch_size != common["batch_size"]):
        raise ValueError("Current input/checkpoint/config differs")
    path = root/"caution_scores.jsonl"
    tmp = root/"caution_scores.jsonl.tmp"
    count = mismatches = 0
    sumerr = maxerr = 0.
    with a.original.open() as original, tmp.open("w",encoding="utf-8") as out:
        for i,m in enumerate(manifests):
            with (root/f"rank_{i}"/"caution_scores.jsonl").open() as src:
                for j,line in enumerate(src):
                    if j >= 128000: raise ValueError("Extra rank rows")
                    row = json.loads(line)
                    raw = original.readline()
                    if not raw: raise ValueError("Extra scored candidate")
                    orig = json.loads(raw)
                    if int(orig["dataset_index"]) != i*250+j//N or int(orig["sample_index"]) != j%N:
                        raise ValueError("Original order mismatch")
                    for key in ("dataset","split","trial_id","dataset_index","instance_id","sample_index","candidate_id","correct","response_sha256"):
                        if row[key] != orig[key]: raise ValueError("Merge identity mismatch: "+key)
                    source_hash(orig)
                    if (row["backprop_config"] != m or row["input_fingerprint"] != digest(
                        {"source":orig,"context":{"scoring":"existing_caution_batch_score"}})):
                        raise ValueError("Merge provenance mismatch")
                    r = finite(row["reward_model_score"])
                    rm = finite(row["caution_reward_score"])
                    rnd = finite(row["rnd_score"])
                    if r != finite(orig["reward_model_score"]) or finite(row["caution_uncertainty"]) != -rnd or rnd > 1e-7:
                        raise ValueError("Invalid merged score")
                    err = abs(r-rm)
                    sumerr += err
                    maxerr = max(maxerr,err)
                    mismatches += not math.isclose(r,rm,rel_tol=1e-4,abs_tol=1e-4)
                    # Manifest is recorded once in the merged directory, not repeated per candidate.
                    compact = {k:v for k,v in row.items() if k not in ("backprop_config","reward_after","finite")}
                    out.write(json.dumps(compact,ensure_ascii=False,allow_nan=False)+"\n")
                    count += 1
                if count != (i+1)*128000:
                    raise ValueError("Missing rank rows")
            print(f"Merged rank {i}: {count:,}/512,000",flush=True)
        if original.readline() or count != P*N:
            raise ValueError("Original/merged count mismatch")
    tmp.replace(path)
    atomic_json(root/"manifest.json",dict(common,questions=P,worker_manifests=manifests))
    atomic_json(root/"summary.json",dict(candidates=count,mean_rm_absolute_difference=sumerr/count,
        max_rm_absolute_difference=maxerr,rm_mismatches_at_1e_4=mismatches,
        original_reward_preserved=True,normalization=False,lambda_sweep=False))
    print("Complete:",path,flush=True)


def gpu_free(gpus):
    output = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used",
        "--format=csv,noheader,nounits"],text=True)
    active = set(subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid",
        "--format=csv,noheader"],text=True).splitlines())
    active = {x.strip() for x in active}
    table = {}
    for line in output.splitlines():
        idx,uuid,mem = map(str.strip,line.split(","))
        table[idx] = int(mem)<1024 and uuid not in active
    if not all(g in table for g in gpus):
        raise ValueError("Requested GPU missing")
    return all(table[g] for g in gpus)


def controller(a):
    root = a.output_dir.expanduser().resolve()
    root.mkdir(parents=True,exist_ok=True)
    a.original = a.original.expanduser().resolve()
    a.predictor = a.predictor.expanduser().resolve()
    if not a.original.is_file() or not (a.predictor/"rnd_predictor.pt").is_file() or not (a.predictor/"rnd_config.json").is_file():
        raise FileNotFoundError("Source or predictor missing")
    lock = (root/".controller.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.merge_only:
            merge(a,root)
            return
        gpus = a.gpus.split(",")
        if len(gpus)!=4 or len(set(gpus))!=4 or not all(g.isdigit() for g in gpus):
            raise ValueError("Four distinct GPU indices required")
        while not gpu_free(gpus):
            if not a.wait_for_free:
                raise RuntimeError("Requested GPUs occupied; do not start")
            print(time.strftime("%F %T"),"Waiting for all four authorized GPUs to become free",flush=True)
            time.sleep(30)
        jobs = []
        logs = []
        try:
            for i,g in enumerate(gpus):
                d = root/f"rank_{i}"
                d.mkdir(exist_ok=True)
                (d/"progress.json").unlink(missing_ok=True)
                log = (d/"run.log").open("a",buffering=1)
                logs.append(log)
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=g,OMP_NUM_THREADS="2",
                    OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")
                cmd = [sys.executable,"-u","-m","ensemble.evaluation.baseline6.score_caution_same_pool",
                    "--original",str(a.original),"--predictor",str(a.predictor),"--output-dir",str(d),
                    "--batch-size",str(a.batch_size),"--rank",str(i),"--world-size","4"]
                proc = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                jobs.append((i,g,proc,d))
            while True:
                total = new = 0
                rates = 0.
                etas = []
                lines = []
                for i,g,proc,d in jobs:
                    pf = d/"progress.json"
                    q = json.loads(pf.read_text()) if pf.exists() else {}
                    done = q.get("done",0)
                    fresh = q.get("new",0)
                    rate = q.get("rate",0.)
                    eta = q.get("eta")
                    total += done
                    new += fresh
                    if proc.poll() is None:
                        rates += rate
                        if done < 128000: etas.append(eta)
                    et = "--" if eta is None else f"{eta/3600:.2f}h"
                    lines.append(f"GPU {g} | rank {i} | {done:7,}/128,000 ({100*done/128000:6.2f}%) | "
                        f"{rate:6.2f}/s | ETA {et} | {q.get('status','starting')} | exit={proc.poll()}")
                overall = "--" if any(x is None for x in etas) else f"{max(etas,default=0)/3600:.2f}h"
                lines.append(f"TOTAL {total:,}/512,000 ({100*total/512000:.2f}%) | new={new:,} | "
                    f"resumed={total-new:,} | {rates:.2f}/s | ETA {overall}")
                if sys.stdout.isatty(): sys.stdout.write("\x1b[2J\x1b[H")
                print("\n".join(lines),flush=True)
                if any(p.poll() not in (None,0) for _,_,p,_ in jobs):
                    raise RuntimeError("Worker failed; inspect rank_*/run.log. Restart to resume.")
                if all(p.poll() is not None for _,_,p,_ in jobs):
                    break
                time.sleep(2 if sys.stdout.isatty() else 30)
        finally:
            for _,_,proc,_ in jobs:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
            for _,_,proc,_ in jobs:
                proc.wait()
            for log in logs: log.close()
        merge(a,root)
    finally:
        lock.close()


if __name__ == "__main__":
    main()

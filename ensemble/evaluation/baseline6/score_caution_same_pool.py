"""Score exact Baseline6 GSM8K candidates with the existing Caution predictor.
Run from Caution with PYTHONPATH containing both repositories.
No training, normalization or lambda sweep. Strict prefix resume.
"""
import argparse
import hashlib
import inspect
import json
import math
import time
from pathlib import Path

from ensemble.evaluation.baseline6.common import ResumeWriter, groups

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
    a = p.parse_args()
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
    config = dict(version=1, source=str(a.original),
                  source_size=a.original.stat().st_size,
                  source_mtime_ns=a.original.stat().st_mtime_ns,
                  predictor=str(a.predictor), predictor_sha256=sha_file(checkpoint),
                  predictor_config=saved, loader=LOAD, batch_size=a.batch_size,
                  dataset="gsm8k", split="test", trial_id=1,
                  questions=1 if a.smoke else P, candidates=N,
                  normalization=False, lambda_sweep=False,
                  rnd_score_convention="negative_uncertainty")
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
    rm_error = []
    started = time.monotonic()
    total = config["questions"] * N
    it = groups(a.original, N)
    try:
        for q, rows in enumerate(it):
            if q >= config["questions"]:
                if not a.smoke:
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
                if done % 512 == 0 or done == total:
                    rate = new / max(time.monotonic()-started, 1e-9)
                    eta = (total-done)/rate/3600 if rate else float("inf")
                    print(f"{done:,}/{total:,} ({100*done/total:.2f}%) new={new:,} "
                          f"resumed={done-new:,} {rate:.2f}/s ETA={eta:.2f}h", flush=True)
        writer.finish()
        if seen != config["questions"] or done != total:
            raise ValueError("Incomplete source/output")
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


if __name__ == "__main__":
    main()

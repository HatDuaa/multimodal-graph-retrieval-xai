"""Results by caption group on test for the fixed models: CLIP, main_r3 (level 1) and countonly_factual_r3.

Post-hoc analysis after both models were fixed and test was scored (level 1 on 2026-09-25, countonly on 2026-10-25). It
selects nothing: same checkpoints (checkpoint_best.pt, picked on val R@1), same test candidates, same group rules as the
val analysis (scripts/improve/alpha_groups_countonly.py, caption_groups). It only splits the per-caption ranks that the
one-time test scoring did not keep.

Checks before anything is written:
- the test candidates reproduce the level-1 CLIP test baseline;
- every seed's overall test R@1 equals the stored one-time test metrics exactly; R@5, R@10 within one caption and MRR
  within 1/(2n) (the rebuilt CLIP scores differ by one rounding unit on 0.07% of the scores; differences are recorded)
  (experiments/level1/test/metrics_main_r3.json, experiments/improve/test/metrics_countonly_factual_r3.json).
Per group: N, R@1 and MRR of each model (3 seeds, mean +- std), countonly - CLIP and countonly - main_r3 with a
caption-level paired bootstrap 95% CI (seed-averaged hits, 2,000 resamples, rng 2026) and Welch's t-test over the
3 + 3 seeds for countonly - main_r3. Writes experiments/improve/test-groups/groups_test.json once.

usage: python scripts/improve/test_groups_countonly.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.improve.alpha_groups_countonly import bootstrap_ci, caption_groups, mean_std  # noqa: E402
from src.data.graph_store import GraphStore  # noqa: E402
from src.eval.metrics import evaluate  # noqa: E402
from src.train_graph_reranker import load_run_model  # noqa: E402
from src.utils.config import REPO_ROOT, load_config  # noqa: E402

RUNS = {"countonly": [REPO_ROOT / "experiments/improve/count-only" / f"countonly_factual_r3_seed{k}" for k in range(3)],
        "main_r3": [REPO_ROOT / "experiments/level1/gat" / f"main_r3_seed{k}" for k in range(3)]}
STORED = {"countonly": REPO_ROOT / "experiments/improve/test/metrics_countonly_factual_r3.json",
          "main_r3": REPO_ROOT / "experiments/level1/test/metrics_main_r3.json"}
CLIP_BASELINE = REPO_ROOT / "experiments/level1/clip_baseline/metrics_test.json"
OUT = REPO_ROOT / "experiments/improve/test-groups/groups_test.json"
METRICS = ("recall@1", "recall@5", "recall@10", "mrr")


@torch.no_grad()
def test_ranks(model, store, device, batch_size=256):
    arrays = store.candidates("test")
    caption_ids = [str(c) for c in arrays["caption_ids"]]
    ranks, ranked = np.zeros(len(caption_ids), dtype=np.int64), []
    for start in range(0, len(caption_ids), batch_size):
        batch = store.batch(caption_ids[start:start + batch_size], device)
        fused, _ = model(batch)
        order = torch.argsort(fused, dim=-1, descending=True, stable=True).cpu().numpy()
        rows = np.take_along_axis(batch["candidate_ids"], order, axis=1)
        ranked.extend(rows.tolist())
        for row, gold in enumerate(batch["gold"]):
            hits = np.flatnonzero(rows[row] == gold)
            ranks[start + row] = hits[0] + 1 if len(hits) else 51
    return ranks, evaluate(ranked, arrays["gold"].tolist())


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: written once")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stores = {"countonly": GraphStore(load_config(REPO_ROOT / "configs/count_v1_test.yaml"), splits=("test",), allow_test=True),
              "main_r3": GraphStore(load_config(), splits=("test",), allow_test=True)}
    arrays = stores["countonly"].candidates("test")
    for key in ("caption_ids", "candidate_ids", "gold"):
        assert np.array_equal(arrays[key], stores["main_r3"].candidates("test")[key]), key
    clip = evaluate(arrays["candidate_ids"].tolist(), arrays["gold"].tolist())
    reference = json.loads(CLIP_BASELINE.read_text(encoding="utf-8"))["per_seed"]["0"]
    for key in METRICS:
        assert abs(clip[key] - reference[key]) < 1e-9, ("clip", key, clip[key], reference[key])
    clip_rank = np.where(arrays["gold_rank"] > 0, arrays["gold_rank"], 51)

    ranks, checks = {}, {}
    for name, runs in RUNS.items():
        stored = json.loads(STORED[name].read_text(encoding="utf-8"))["per_seed"]
        ranks[name] = []
        for seed, run in enumerate(runs):
            model = load_run_model(run, device, store=stores[name])[0]  # also sets the run's graph structure
            seed_ranks, metrics = test_ranks(model, stores[name], device)
            # R@1 (the groups' metric) must be exact. The rebuilt CLIP scores differ from the first build by one unit of
            # their 5-decimal rounding on 0.07% of the scores (rebuild_manifest.json), which may swap a neighbouring
            # pair lower in the list: R@5, R@10 may differ by at most one caption, MRR by at most 1/(n*2).
            n = metrics["n_queries"]
            diff = {k: metrics[k] - stored[str(seed)][k] for k in METRICS}
            assert abs(diff["recall@1"]) <= 1e-12, (run.name, diff)
            assert all(abs(diff[k]) <= 1 / n + 1e-12 for k in ("recall@5", "recall@10")), (run.name, diff)
            assert abs(diff["mrr"]) <= 1 / (2 * n), (run.name, diff)
            ranks[name].append(seed_ranks)
            checks[run.name] = {**{k: metrics[k] for k in METRICS},
                                "captions_off_from_stored": {k: round(diff[k] * n, 3) for k in METRICS}}
            print(run.name, json.dumps(checks[run.name]), flush=True)

    groups = caption_groups(stores["countonly"], arrays)
    hit = {name: np.stack([r == 1 for r in rs]).astype(np.float64) for name, rs in ranks.items()}
    recip = {name: np.stack([np.where(r <= 50, 1 / r, 0.) for r in rs]) for name, rs in ranks.items()}
    hit["clip"] = (clip_rank == 1).astype(np.float64)[None]
    recip["clip"] = np.where(clip_rank <= 50, 1 / clip_rank, 0.)[None]
    rng = np.random.default_rng(2026)
    result = {"rule": __doc__, "time": time.strftime("%F %T %z"),
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO_ROOT).strip(),
              "checks": checks, "groups": {}}
    for name, mask in groups.items():
        if not mask.any():
            continue
        row = {"n": int(mask.sum()), "share": float(mask.mean())}
        for model_name in ("clip", "main_r3", "countonly"):
            r1, mrr = 100 * hit[model_name][:, mask].mean(1), 100 * recip[model_name][:, mask].mean(1)
            row[model_name] = {"recall@1": mean_std(r1) if len(r1) > 1 else [float(r1[0]), 0.],
                               "mrr": mean_std(mrr) if len(mrr) > 1 else [float(mrr[0]), 0.],
                               "recall@1_per_seed": r1.tolist()}
        new, old, base = hit["countonly"][:, mask].mean(0), hit["main_r3"][:, mask].mean(0), hit["clip"][0, mask]
        row["countonly_minus_clip"] = {"recall@1": 100 * float((new - base).mean()),
                                       "ci95": [100 * x for x in bootstrap_ci(new - base, rng)]}
        welch = stats.ttest_ind(row["countonly"]["recall@1_per_seed"], row["main_r3"]["recall@1_per_seed"], equal_var=False)
        row["countonly_minus_main_r3"] = {"recall@1": 100 * float((new - old).mean()),
                                          "ci95": [100 * x for x in bootstrap_ci(new - old, rng)],
                                          "welch_t": float(welch.statistic), "welch_p": float(welch.pvalue)}
        result["groups"][name] = row
        print(name, row["n"], json.dumps({k: [round(x, 2) for x in row[k]["recall@1"]] for k in ("clip", "main_r3", "countonly")}),
              round(row["countonly_minus_clip"]["recall@1"], 2), [round(x, 2) for x in row["countonly_minus_clip"]["ci95"]],
              round(row["countonly_minus_main_r3"]["recall@1"], 2), [round(x, 2) for x in row["countonly_minus_main_r3"]["ci95"]],
              round(welch.pvalue, 4), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()

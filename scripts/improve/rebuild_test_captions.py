"""Rebuild the caption side of the test data (deleted with the 4090 checkout) for the post-hoc group analysis.

The image side of count_v1_test (graphs, count buckets, extra part vectors) is still on disk; only the caption files are
rebuilt, with the same functions and settings as the first build, and each output is checked against what was recorded:
0. CLIP top-50 of val and test (the gitignored top50_<split>.json; the local copies were the GELU-feature ones, moved to
   experiments/level1/clip_baseline/archive-gelu-local/): same computation as src/retrieval/clip_baseline.py on the
   current QuickGELU features, without rewriting its committed metrics. Its metrics must equal metrics_<split>.json, and
   the val top-50 must have the order of the original candidates_val.npz kept on the team Drive (--drive-val), scores
   within one unit of their 5-decimal rounding;
1. level-1 candidates (scripts/evaluate_test.package_test_candidates, from top50_test.json): sha256 recorded against
   data/MANIFEST.md (it differs when a rounded score differs, see step 0);
2. level-1 caption graphs (sng, as scripts/build_graph_data.py --stage queries writes them): sha256 must equal
   data/MANIFEST.md;
3. FACTUAL-T5 large caption graphs (as scripts/improve/parse_captions.py --parser factual-large, beam 5; batch 64 on the
   4090, --batch-size here because batch 64 overflows an 8 GB card; on an RTX 3070 with batch 16 a few captions parse
   differently, so the test parse was redone on the 4090 with parse_captions.py --batch-size 64 --chunk-size 8192 and
   copied to data/processed/parsers/ before this script ran, see --factual-source), packaged as
   factual_v1 (scripts/improve/package_factual.py) and as count_v1_test (package_group.caption_side): the count statistics
   must equal experiments/improve/test-prep/manifest_count_v1_test.json and every caption part must have a vector.
Symlinked candidates of the first build are copied here (Windows). Nothing is scored; existing files are never replaced.
Writes experiments/improve/test-groups/rebuild_manifest.json.

usage: python scripts/improve/rebuild_test_captions.py --drive-val "G:/My Drive/.../data/processed/candidates_val.npz"
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.build_graph_data import write_json  # noqa: E402
from scripts.evaluate_test import package_test_candidates  # noqa: E402
from scripts.improve.package_group import caption_side  # noqa: E402
from scripts.improve.package_test_count_v1 import query_keys  # noqa: E402
from src.utils.config import REPO_ROOT, load_config, resolve  # noqa: E402

EXPECTED = {"candidates_test.npz": "75448b186b67e6cd98f36fcb418e15aabf7c3e587a6630a131cb9251eb759a86",
            "query_graphs_test.json": "e5972020e319891c05253c39bf91ca35b103740bbad7c3e505414745e8b4f84e"}
FIRST_BUILD = REPO_ROOT / "experiments/improve/test-prep/manifest_count_v1_test.json"
OUT = REPO_ROOT / "experiments/improve/test-groups/rebuild_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_new(source: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def clip_top50(cfg, checks, notes, drive_val):
    """src/retrieval/clip_baseline.py for val and test, writing only the missing top50_<split>.json."""
    import numpy as np
    from src.eval.metrics import DEFAULT_KS, evaluate
    from src.features.extract_clip import load_features
    from src.retrieval.faiss_index import CosineIndex
    top_k, out_dir = cfg["retrieval"]["top_k"], resolve(cfg, "experiments") / "level1" / "clip_baseline"
    img_feats, img_ids, encoder = load_features(resolve(cfg, "features") / "vg_coco_image")
    cap_feats, cap_ids, cap_encoder = load_features(resolve(cfg, "features") / "vg_coco_caption")
    assert encoder == cap_encoder == "ViT-B-32-quickgelu/openai", (encoder, cap_encoder)
    img_row, cap_row = {i: r for r, i in enumerate(img_ids)}, {c: r for r, c in enumerate(cap_ids)}
    for split in ("val", "test"):
        images = json.loads((resolve(cfg, "splits") / f"vg_coco_{split}.json").read_text(encoding="utf-8"))["images"]
        pool_ids = [im["image_id"] for im in images]
        queries = [(c["caption_id"], im["image_id"]) for im in images for c in im["captions"]]
        index = CosineIndex(img_feats[[img_row[i] for i in pool_ids]], pool_ids)
        scores, ranked = index.search(cap_feats[[cap_row[c] for c, _ in queries]], top_k)
        metrics = evaluate(ranked, [g for _, g in queries], ks=tuple(DEFAULT_KS) + (top_k,))
        stored = json.loads((out_dir / f"metrics_{split}.json").read_text(encoding="utf-8"))["per_seed"]["0"]
        checks[f"clip_{split}_metrics_match_committed"] = all(abs(metrics[k] - stored[k]) < 1e-12 for k in stored)
        rows = [{"caption_id": c, "gold": g, "ranked": r, "scores": np.round(s, 5).tolist()}
                for (c, g), r, s in zip(queries, ranked, scores)]
        if split == "val":
            original = np.load(drive_val)
            by_caption = {row["caption_id"]: row for row in rows}
            ids = [str(c) for c in original["caption_ids"]]
            # Scores are stored rounded to 5 decimals; a last-bit difference of the float32 cosine between CPUs flips
            # the rounding of a few of them by one unit (1e-5). The order must be identical.
            diff = np.abs(original["clip_scores"] - np.asarray([by_caption[c]["scores"] for c in ids], dtype=np.float32))
            checks["clip_val_top50_order_matches_drive_candidates"] = bool(
                np.array_equal(original["candidate_ids"], np.asarray([by_caption[c]["ranked"] for c in ids])))
            checks["clip_val_scores_within_one_rounding_unit"] = bool(diff.max() <= 1.01e-5)
            notes["clip_val_scores_differing"] = int((diff > 1e-7).sum())
            notes["clip_val_scores_total"] = int(diff.size)
        path = out_dir / f"top{top_k}_{split}.json"
        if not path.exists():
            path.write_text(json.dumps(rows), encoding="utf-8")
        print(split, {k: v for k, v in checks.items() if split in k}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-val", type=Path, required=True, help="original candidates_val.npz from the team Drive")
    parser.add_argument("--batch-size", type=int, default=16, help="FACTUAL-T5 batch size")
    parser.add_argument("--factual-source", default="parsed here",
                        help="where an already present FACTUAL parse came from (recorded in the manifest)")
    args = parser.parse_args()
    started = time.time()
    cfg, factual_cfg = load_config(), load_config(REPO_ROOT / "configs/factual_v1.yaml")
    count_cfg = load_config(REPO_ROOT / "configs/count_v1_test.yaml")
    processed = resolve(cfg, "processed")
    images = json.loads((resolve(cfg, "splits") / "vg_coco_test.json").read_text(encoding="utf-8"))["images"]
    captions = [(c["caption_id"], c["text"]) for im in images for c in im["captions"]]
    manifest = {"date": time.strftime("%F %T %z"), "captions": len(captions), "factual_batch_size": args.batch_size, "factual_source": args.factual_source,
                "checks": {}, "notes": {}}

    clip_top50(cfg, manifest["checks"], manifest["notes"], args.drive_val)
    if not all(manifest["checks"].values()):
        raise SystemExit(f"CLIP top-50 does not reproduce the committed baseline: {manifest['checks']}")
    candidates = package_test_candidates(cfg)
    # Same arrays as the first build up to the score rounding above, so the file hash is recorded, not required.
    manifest["notes"]["level1_candidates_sha256_matches_manifest"] = sha256(candidates) == EXPECTED["candidates_test.npz"]
    print("candidates", manifest["notes"], flush=True)

    sng_path = processed / "query_graphs_test.json"
    if not sng_path.exists():
        from src.graph.parse_query import parse_many
        parsed = parse_many([text for _, text in captions], 8)
        write_json(sng_path, {cid: graph for (cid, _), graph in zip(captions, parsed)})
    manifest["checks"]["level1_caption_graphs_sha256_matches"] = sha256(sng_path) == EXPECTED["query_graphs_test.json"]
    print("sng", manifest["checks"], flush=True)

    parsers = processed / "parsers"
    graphs_path, raw_path = parsers / "query_graphs_test_factual-large.json", parsers / "raw_test_factual-large.json"
    if not graphs_path.exists():
        from src.graph.caption_parsers import FactualParser, convert
        model = FactualParser("lizhuang144/flan-t5-large-VG-factual-sg", batch_size=args.batch_size)
        began = time.time()
        raw, raw_text = model.parse([text for _, text in captions])
        manifest["factual_seconds_generate"] = time.time() - began
        manifest["factual_failed_outputs"] = sum(bool(r.get("failed")) for r in raw)
        parsers.mkdir(parents=True, exist_ok=True)
        graphs_path.write_text(json.dumps({cid: g for (cid, _), g in zip(captions, convert(raw))}), encoding="utf-8")
        raw_path.write_text(json.dumps({cid: t for (cid, _), t in zip(captions, raw_text)}), encoding="utf-8")
    graphs = json.loads(graphs_path.read_text(encoding="utf-8"))
    assert set(graphs) == {cid for cid, _ in captions}

    factual_out = resolve(factual_cfg, "processed")
    if not (factual_out / "query_graphs_test.json").exists():
        factual_out.mkdir(parents=True, exist_ok=True)
        (factual_out / "query_graphs_test.json").write_text(json.dumps(graphs), encoding="utf-8")
    if not (factual_out / "candidates_test.npz").exists():
        copy_new(candidates, factual_out / "candidates_test.npz")

    count_out = resolve(count_cfg, "processed")
    count_out.mkdir(parents=True, exist_ok=True)
    side = {"captions": {}}
    caption_side(factual_cfg, "test", count_out, side)
    copy_new(candidates, count_out / "candidates_test.npz")
    first = json.loads(FIRST_BUILD.read_text(encoding="utf-8"))["captions"]["test"]
    manifest["count_v1_test_captions"] = side["captions"]["test"]
    manifest["checks"]["count_statistics_match_first_build"] = side["captions"]["test"] == first
    queries = json.loads((count_out / "query_graphs_test.json").read_text(encoding="utf-8"))
    known = set(json.loads((resolve(factual_cfg, "features") / "vg_coco_graph_parts.ids.json").read_text(encoding="utf-8"))["ids"])
    extra = REPO_ROOT / (count_cfg["paths"]["extra_parts"] + ".ids.json")
    known |= set(json.loads(extra.read_text(encoding="utf-8"))["ids"])
    missing = {k for g in queries.values() for k in query_keys(g)} - known
    manifest["checks"]["every_caption_part_has_a_vector"] = not missing
    manifest["missing_part_keys"] = sorted(missing)[:50]
    manifest["seconds"] = time.time() - started
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["checks"]), flush=True)
    if not all(manifest["checks"].values()):
        raise SystemExit("a check failed: see " + str(OUT))


if __name__ == "__main__":
    main()

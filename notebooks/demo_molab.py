import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        r"""
        # Level-1 demo on molab (Gradio, pool val)

        Runs `app/demo_app.py --split val` with the main model `countonly_factual_r3_seed0` on a molab GPU and
        prints a public `*.gradio.live` link to open from any browser.

        **Before you start:** turn on the GPU (notebook specs button), then upload `checkpoint_best.pt`
        below (SHA-256 `b065eb16…`). Data comes from the group's Drive folder; VG images come from the
        Visual Genome servers.

        | Stage | What | Time (rough) |
        |---|---|---|
        | 1 Setup | clone `main`, install requirements, FACTUAL parser, spaCy model | 5 min |
        | 2 Data | checkpoint, 2.3 GB of graphs and features, 2 126 val images | 10 min |
        | 3 Launch | start the demo, warm it up, print the share link | 3–15 min (first run downloads FACTUAL-T5) |

        molab stops a session after 90 min idle: launch about 30 min before the talk. The share link lasts
        until the session stops.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    ckpt = mo.ui.file(label="checkpoint_best.pt", filetypes=[".pt"], kind="area")
    branch = mo.ui.text(value="main", label="git branch")
    mo.vstack([ckpt, branch])
    return branch, ckpt


@app.cell
def _():
    import hashlib
    import re
    import subprocess
    import sys
    import time
    from pathlib import Path

    WORK = Path.home() / "work"
    REPO = WORK / "multimodal-graph-retrieval-xai"
    PY = sys.executable
    RUN = REPO / "experiments" / "improve" / "count-only" / "countonly_factual_r3_seed0"
    CKPT_SHA = "b065eb16f26c0bdd976970b6849f5c1fb6b62a062bc55e1ebcaf6e2fb9ae3631"
    LOG = WORK / "demo.log"

    # Drive file ids (group data folder) -> path in the repo. Only what the val demo reads.
    DRIVE_FILES = {
        "13dJHXxyjJ28yDFTqJ7HzVa2TqUM3Q4sH": "data/features/vg_coco_image.npy",
        "1V54FdaY824fpVaMONbPb7qu_RWnYoCxQ": "data/features/vg_coco_image.ids.json",
        "1IDdCYP6IIKwXs1mrrW7UCIlv9mt5SgFV": "data/features/factual_v1/vg_coco_graph_parts.npy",
        "18lJzuB0m8KTMgD9ZCuNOGTT9GaANhDLN": "data/features/factual_v1/vg_coco_graph_parts.ids.json",
        "1vNrucjEBdphBMLfI9BqTZP7tOQsYzR4K": "data/features/merge_v1/vg_coco_graph_parts_extra.npy",
        "11rj4z9wLvbfTh1dFI1CB3lHFOPY_UQGx": "data/features/merge_v1/vg_coco_graph_parts_extra.ids.json",
        "1ykODD5Eo-MRv28hPym9VfG5B_X2zFi4b": "data/graphs/merge_v1/vg_coco_scene_graphs.jsonl",
        "1oD2nIg9NJZ7o_RzHm9LXjxq9psVBKP5f": "data/graphs/count_v1/count_buckets.json",
    }

    def sh(cmd, cwd=None, check=True):
        """Run a shell command, print the tail of its output, raise on failure."""
        print(f"$ {cmd}")
        r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(r.stdout[-4000:])
        if check and r.returncode != 0:
            raise RuntimeError(f"exit {r.returncode}: {cmd}")
        return r.stdout

    def pip(*args):
        r = subprocess.run([PY, "-m", "pip", "install", "-q", *args], text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode != 0:            # uv-managed venv without pip
            sh(f"uv pip install --python {PY} -q " + " ".join(args))

    def sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    return CKPT_SHA, DRIVE_FILES, LOG, PY, REPO, RUN, WORK, pip, re, sh, sha256, subprocess, time


@app.cell
def _(mo):
    b_setup = mo.ui.run_button(label="1 · Setup")
    b_data = mo.ui.run_button(label="2 · Data")
    b_launch = mo.ui.run_button(label="3 · Launch demo")
    mo.hstack([b_setup, b_data, b_launch])
    return b_data, b_launch, b_setup


@app.cell
def _(PY, REPO, WORK, b_setup, branch, mo, pip, sh):
    mo.stop(not b_setup.value, mo.md("Stage 1 not run yet."))
    WORK.mkdir(parents=True, exist_ok=True)
    if not REPO.exists():
        sh(f"git clone -b {branch.value} https://github.com/HatDuaa/multimodal-graph-retrieval-xai.git {REPO}")
    else:
        sh(f"git fetch origin && git checkout {branch.value} && git pull --ff-only", cwd=REPO)
    pip("-r", str(REPO / "requirements.txt"))
    pip("--no-deps", "FactualSceneGraph==0.7.3")   # its declared deps would downgrade torch
    pip("gdown")
    sh(f"{PY} -m spacy download en_core_web_sm")
    sh(f"{PY} -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"")
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)
    mo.md("Setup done.")
    return


@app.cell
def _(CKPT_SHA, DRIVE_FILES, PY, REPO, RUN, b_data, ckpt, mo, sh, sha256):
    mo.stop(not b_data.value, mo.md("Stage 2 not run yet."))
    _path = RUN / "checkpoint_best.pt"
    if ckpt.value:
        _path.write_bytes(ckpt.contents())
    if not _path.exists():
        raise RuntimeError("upload checkpoint_best.pt first")
    if sha256(_path) != CKPT_SHA:
        raise RuntimeError(f"checkpoint SHA-256 is {sha256(_path)}, expected {CKPT_SHA}")
    for _fid, _rel in DRIVE_FILES.items():
        _dest = REPO / _rel
        if not _dest.exists():
            _dest.parent.mkdir(parents=True, exist_ok=True)
            sh(f"{PY} -m gdown -q {_fid} -O {_dest}")
    sh(f"{PY} scripts/download_images.py --splits val 2>&1 | tail -2", cwd=REPO)
    sh("du -sh data/features data/graphs data/raw/images", cwd=REPO, check=False)
    mo.md("Data done: checkpoint verified, graphs, features and val images in place.")
    return


@app.cell
def _(LOG, PY, REPO, b_launch, mo, re, subprocess, time):
    mo.stop(not b_launch.value, mo.md("Stage 3 not run yet."))
    import os
    _env = dict(os.environ, GRADIO_SHARE="True", PYTHONUNBUFFERED="1")
    _log = open(LOG, "w")
    demo_proc = subprocess.Popen([PY, "app/demo_app.py", "--split", "val"], cwd=REPO, env=_env,
                                 stdout=_log, stderr=subprocess.STDOUT)
    share_url = None
    for _ in range(1800):                # up to 30 min: the first run downloads FACTUAL-T5 large
        time.sleep(1)
        _m = re.search(r"https://[\w.-]+\.gradio\.live", LOG.read_text(errors="replace"))
        if _m:
            share_url = _m.group(0)
            break
        if demo_proc.poll() is not None:
            break
    if share_url:
        _out = mo.md(f"**Demo:** [{share_url}]({share_url})\n\nRun one query first so the models are warm.")
    else:
        _out = mo.md("No share link yet. Log tail:\n\n```\n" + LOG.read_text(errors="replace")[-3000:] + "\n```")
    _out
    return demo_proc, share_url


@app.cell
def _(mo):
    b_log = mo.ui.run_button(label="Show demo log")
    b_log
    return (b_log,)


@app.cell
def _(LOG, b_log, mo):
    mo.stop(not b_log.value)
    mo.md("```\n" + LOG.read_text(errors="replace")[-4000:] + "\n```")
    return


if __name__ == "__main__":
    app.run()

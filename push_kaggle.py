"""Build a self-contained Kaggle GPU notebook from rocket3d/ and push via Kaggle API."""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
KERNEL_DIR = os.path.join(ROOT, "kaggle_kernel")
KERNEL_SLUG = "rocket-descent-3d-rl-benchmark"


def read_src(rel_path: str) -> str:
    with open(os.path.join(ROOT, rel_path), "r", encoding="utf-8") as f:
        return f.read()


def make_notebook() -> dict:
    files_to_embed = [
        "rocket3d/__init__.py",
        "rocket3d/config.py",
        "rocket3d/env3d.py",
        "rocket3d/controllers.py",
        "rocket3d/agents.py",
        "rocket3d/eval_utils.py",
        "train_benchmark.py",
    ]
    write_lines = [
        "import os",
        "os.makedirs('rocket3d', exist_ok=True)",
        "FILES = {",
    ]
    for rel in files_to_embed:
        write_lines.append(f"    {rel!r}: {read_src(rel)!r},")
    write_lines.append("}")
    write_lines.extend([
        "for path, content in FILES.items():",
        "    with open(path, 'w', encoding='utf-8') as f:",
        "        f.write(content)",
        "print('Wrote', len(FILES), 'source files.')",
    ])

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 3D 6-DoF Rocket Descent Using Reinforcement Learning (Group 18 - HUST)\n",
                "Trains PPO, A2C, SAC, TD3 on GPU and compares against PID-3D and LQR-3D baselines.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!nvidia-smi\n",
                "!python -c \"import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())\"",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["\n".join(write_lines)],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!PYTHONUNBUFFERED=1 python train_benchmark.py --out-dir /kaggle/working/outputs\n",
                "import shutil, glob, os\n",
                "for p in glob.glob('/kaggle/working/outputs/*.json') + glob.glob('/kaggle/working/outputs/plots/*.png'):\n",
                "    shutil.copy2(p, '/kaggle/working/' + os.path.basename(p))\n",
                "print('Artifacts ready:', sorted(os.listdir('/kaggle/working')))",
            ],
        },
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def kaggle_env() -> dict:
    cred_path = os.path.expanduser("~/.kaggle/kaggle.json")
    with open(cred_path, "r", encoding="utf-8") as f:
        creds = json.load(f)
    env = os.environ.copy()
    env["KAGGLE_USERNAME"] = creds["username"]
    env["KAGGLE_KEY"] = creds["key"]
    env["KAGGLE_API_TOKEN"] = creds["key"]
    return env, creds["username"]


def main():
    os.makedirs(KERNEL_DIR, exist_ok=True)
    env, username = kaggle_env()

    meta = {
        "id": f"{username}/{KERNEL_SLUG}",
        "title": "Rocket Descent 3D RL Benchmark",
        "code_file": "kaggle_runner.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(os.path.join(KERNEL_DIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    nb = make_notebook()
    with open(os.path.join(KERNEL_DIR, "kaggle_runner.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print("Pushing kernel", meta["id"], "to Kaggle GPU...")
    r = subprocess.run(
        [sys.executable, "-m", "kaggle", "kernels", "push", "-p", KERNEL_DIR],
        env=env,
        capture_output=True,
        text=True,
    )
    print("Return code:", r.returncode)
    print(r.stdout)
    if r.stderr:
        print(r.stderr)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()

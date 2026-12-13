"""Check Kaggle kernel status and download outputs once complete."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from push_kaggle import kaggle_env, KERNEL_SLUG

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pull", action="store_true", help="Download outputs if complete")
    parser.add_argument("--out-dir", type=str, default=os.path.join(ROOT, "outputs"))
    args = parser.parse_args()

    env, username = kaggle_env()
    kernel_id = f"{username}/{KERNEL_SLUG}"
    r = subprocess.run(
        [sys.executable, "-m", "kaggle", "kernels", "status", kernel_id],
        env=env,
        capture_output=True,
        text=True,
    )
    print(r.stdout.strip())
    if r.stderr.strip():
        print(r.stderr.strip())

    if args.pull:
        os.makedirs(args.out_dir, exist_ok=True)
        r2 = subprocess.run(
            [sys.executable, "-m", "kaggle", "kernels", "output", kernel_id, "-p", args.out_dir],
            env=env,
            capture_output=True,
            text=True,
        )
        print(r2.stdout.strip())
        if r2.stderr.strip():
            print(r2.stderr.strip())
        sys.exit(r2.returncode)


if __name__ == "__main__":
    main()

"""Score a model on my own real / GAN / diffusion test images, through the same pipeline as the app.

Usage:
    python -m eval.own_images_finetuned
    python -m eval.own_images_finetuned --model dima806
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from detector.pipeline import DeepfakePipeline

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_SIDE = 1600      # same limit as the app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="samples/models_test")
    ap.add_argument("--model", default="finetuned")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    pipe = DeepfakePipeline(args.model)
    rows, no_face = [], 0
    for gdir in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
        for f in sorted(gdir.iterdir()):
            if f.suffix.lower() not in EXTS:
                continue
            img = Image.open(f).convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            faces = pipe.analyze_image(np.array(img))
            if not faces:
                no_face += 1
                continue
            rows.append({"group": gdir.name, "file": f.name, "p_fake": faces[0].p_fake})

    df = pd.DataFrame(rows)
    df["flagged_fake"] = df["p_fake"] >= args.threshold
    summary = df.groupby("group").agg(n=("p_fake", "size"), mean=("p_fake", "mean"),
                                      median=("p_fake", "median"),
                                      share_flagged_fake=("flagged_fake", "mean")).round(3)
    print(f"model: {args.model}   threshold: {args.threshold}   (no face found in {no_face} images)")
    print(summary.to_string())

    real = df[df["group"] == "real"]["p_fake"].values
    for g in sorted(set(df["group"]) - {"real"}):
        fake = df[df["group"] == g]["p_fake"].values
        if len(real) and len(fake):
            y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
            print(f"AUC real vs {g}: {roc_auc_score(y, np.r_[real, fake]):.3f}")

    out = Path("eval/results") / f"own_images_{args.model}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()

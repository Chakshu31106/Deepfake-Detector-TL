"""Score the demo videos (FF++ test-split clips) with the app pipeline before recording the demo.

Usage:
    python -m eval.demo_videos_check ~/demo_videos
    python -m eval.demo_videos_check ~/demo_videos --model dima806
"""
import argparse
from pathlib import Path

from detector.aggregate import aggregate
from detector.pipeline import DeepfakePipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model", default="finetuned")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    videos = sorted(Path(args.folder).expanduser().rglob("*.mp4"))
    if not videos:
        raise SystemExit(f"No .mp4 files found under {args.folder}")
    pipe = DeepfakePipeline(args.model)

    print(f"model: {args.model}   threshold: {args.threshold}")
    print(f"{'type':15s} {'video':14s} {'faces':>7s} {'mean':>6s} {'median':>7s} {'top3':>6s}  verdict(mean)")
    for v in videos:
        kind = "real" if v.parent.name.lower() == "original" else "fake"
        method = v.parent.name
        results, _ = pipe.analyze_video(str(v), args.frames)
        scores = [r.faces[0].p_fake for r in results if r.faces]
        if not scores:
            print(f"{method:15s} {v.stem:14s} {'0/' + str(len(results)):>7s}   no face found")
            continue
        mean, med = aggregate(scores, "mean"), aggregate(scores, "median")
        top3 = aggregate(scores, "topk", k=3)
        verdict = "FAKE" if mean >= args.threshold else "real"
        ok = "ok" if (verdict == "FAKE") == (kind == "fake") else "WRONG"
        print(f"{method:15s} {v.stem:14s} {len(scores):>3d}/{len(results):<3d} {mean:6.2f} {med:7.2f} {top3:6.2f}  {verdict} ({ok})")


if __name__ == "__main__":
    main()

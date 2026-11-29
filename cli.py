"""Command line interface. Run:  python -m framepulse <command> --help"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from framepulse import config
from framepulse.filtering import DEFAULT_PARAMS, STRATEGIES, select_frames
from framepulse.video import VideoError


def _progress_printer():
    last = {"stage": None}

    def cb(stage: str, done: int, total: int) -> None:
        if stage != last["stage"]:
            if last["stage"] is not None:
                print()
            last["stage"] = stage
        print(f"\r  {stage:<8} {done}/{total}", end="", flush=True)

    return cb


def _params_from_args(args) -> dict:
    p = {}
    for key in ("threshold", "min_gap", "max_gap"):
        if getattr(args, key, None) is not None:
            p[key] = getattr(args, key)
    if getattr(args, "every", None) is not None:
        p["every_s"] = args.every
    return p


def _add_strategy_args(sp) -> None:
    sp.add_argument("--strategy", choices=[s for s in STRATEGIES if s != "text_change"],
                    default="all", help="which frames to keep (default: all)")
    sp.add_argument("--threshold", type=float, help="SSIM threshold: keep if similarity < threshold")
    sp.add_argument("--min-gap", dest="min_gap", type=float, help="seconds: don't compare closer frames")
    sp.add_argument("--max-gap", dest="max_gap", type=float, help="seconds: force a keep after this long")
    sp.add_argument("--every", type=float, help="seconds between frames for --strategy fixed")


def cmd_process(args) -> int:
    from framepulse.pipeline import process_video

    print(f"Processing {args.video}")
    s = process_video(args.video, interval_s=args.interval, strategy=args.strategy,
                      strategy_params=_params_from_args(args), force=args.force,
                      progress=_progress_printer())
    print()
    if s.cached:
        print("Already processed with these settings (use --force to redo).")
    print(f"video_id     : {s.video_id}")
    print(f"frames       : {s.n_extracted} extracted -> {s.n_selected} indexed "
          f"({s.reduction_pct}% reduction, strategy={s.strategy})")
    print(f"unreadable   : {s.n_unreadable}")
    print(f"timings (s)  : {s.timings_s}")
    return 0


def cmd_preview(args) -> int:
    """Show what a filter would do, with NO OCR/CLIP (fast, no ML needed)."""
    from framepulse.video import load_records

    vdir = config.video_dir(args.video_id)
    records = load_records(vdir)
    res = select_frames(records, vdir, args.strategy, _params_from_args(args))
    print(f"strategy {res.strategy} {res.to_dict()['params']}")
    print(f"kept {res.n_kept}/{res.n_total}  reduction {res.reduction_pct:.2f}%  "
          f"reasons {res.reason_counts}")
    out = vdir / f"preview_{res.strategy}.json"
    out.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
    print(f"decision log: {out}")
    return 0


def cmd_search(args) -> int:
    from framepulse.search import format_timestamp, search

    results = search(args.query, video_id=args.video, top_k=args.k, alpha=args.alpha)
    if not results:
        print("No results. Process a video first (python -m framepulse process <video>).")
        return 1
    for rank, r in enumerate(results, 1):
        snippet = (r.text[:90] + "...") if len(r.text) > 90 else r.text
        print(f"{rank:>2}. [{r.video_id}] {format_timestamp(r.timestamp):>7}  "
              f"score={r.score:.3f} (clip={r.clip_score:.3f}, text={r.text_score:.2f})  {snippet}")
    return 0


def cmd_evaluate(args) -> int:
    from framepulse.evaluate import evaluate, to_markdown

    result = evaluate(args.queries, top_k=args.k, tolerance_s=args.tolerance)
    print(to_markdown(result))
    print(f"Saved to {config.get_data_dir() / 'eval'}")
    return 0


def cmd_list(_args) -> int:
    from framepulse.pipeline import list_videos

    vids = list_videos()
    if not vids:
        print("No processed videos yet.")
    for v in vids:
        st, info = v["state"] or {}, v["info"]
        summ = st.get("summary", {})
        print(f"{v['video_id']:<24} status={st.get('status', 'unknown'):<11} "
              f"duration={info.get('duration_s', 0):.0f}s "
              f"indexed={summ.get('n_selected', '?')}/{summ.get('n_extracted', '?')}")
    return 0


def cmd_demo(args) -> int:
    from framepulse.demo import make_demo_video

    truth = make_demo_video(args.out)
    print(f"Wrote {args.out} and {Path(args.out).with_suffix('.queries.json')}")
    print(f"{len(truth['queries'])} labelled queries for evaluation.")
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="framepulse", description="FramePulse AI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("process", help="extract, (filter), OCR, embed and index a video")
    p.add_argument("video")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between extracted frames")
    p.add_argument("--force", action="store_true", help="redo even if already processed")
    _add_strategy_args(p)
    p.set_defaults(fn=cmd_process)

    p = sub.add_parser("preview-filter", help="see what a filter keeps, without OCR/CLIP")
    p.add_argument("video_id")
    _add_strategy_args(p)
    p.set_defaults(fn=cmd_preview)

    p = sub.add_parser("search", help="natural-language search")
    p.add_argument("query")
    p.add_argument("--video", help="video_id to search (default: all videos)")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.5, help="1=CLIP only, 0=OCR keywords only")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("evaluate", help="compare filtering strategies against labelled queries")
    p.add_argument("queries", help="JSON file with queries and relevant time intervals")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--tolerance", type=float, default=1.0)
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("list", help="list processed videos")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("make-demo-video", help="generate a synthetic lecture + ground truth")
    p.add_argument("--out", default=str(config.raw_dir() / "demo.mp4"))
    p.set_defaults(fn=cmd_demo)

    args = ap.parse_args(argv)
    try:
        sys.exit(args.fn(args))
    except VideoError as exc:
        print(f"Video problem: {exc}", file=sys.stderr)
        sys.exit(2)
    except FileNotFoundError as exc:
        print(f"File problem: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

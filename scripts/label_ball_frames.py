"""Fast 1-click ball annotation tool with Hard-Negative tagging & strict Train/Val split.

Exports BOTH:
  - YOLO dataset (`images/*.jpg`, `labels/*.txt`, `data.yaml`) — empty `.txt` = Hard Negative!
  - WASB/TrackNet CSV (`annotations.csv` with `clip,frame_idx,image_path,visibility,x,y,split`)

Controls inside the OpenCV window:
  - Left Click : mark exact ball center (auto-advances to next frame)
  - Space / N  : mark Hard Negative / No ball visible (e.g., white LED banners, smoke, socks)
  - B          : go back 1 frame to fix a label
  - Q / Esc    : save progress and exit cleanly
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2


def _extract_frames(video_path: Path, out_dir: Path, step: int, max_frames: int, clip_tag: str | None = None) -> list[tuple[int, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    tag = clip_tag or video_path.stem
    saved: list[tuple[int, Path]] = []
    idx = 0
    try:
        while len(saved) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % max(1, step) == 0:
                fp = out_dir / f"{tag}_f{idx:05d}.jpg"
                if not fp.is_file():
                    cv2.imwrite(str(fp), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved.append((idx, fp))
            idx += 1
    finally:
        cap.release()
    return saved


def _write_exports(records: list[dict], out_root: Path, box_px: int = 16) -> None:
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    csv_path = out_root / "annotations.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "frame_idx", "image_path", "visibility", "x", "y", "width", "height", "split"])
        w.writeheader()
        for r in records:
            w.writerow(r)
            src = Path(r["image_path"])
            split = r["split"]
            dst_img = out_root / "images" / split / src.name
            if not dst_img.is_file() and src.is_file():
                dst_img.write_bytes(src.read_bytes())
            lbl_path = out_root / "labels" / split / f"{src.stem}.txt"
            if int(r["visibility"]) == 1:
                iw, ih = float(r["width"]), float(r["height"])
                cx = float(r["x"]) / max(1.0, iw)
                cy = float(r["y"]) / max(1.0, ih)
                bw = min(1.0, box_px / max(1.0, iw))
                bh = min(1.0, box_px / max(1.0, ih))
                lbl_path.write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
            else:
                # Empty file = Hard Negative (teaches YOLO NOT to fire on LED banners/smoke/socks!)
                lbl_path.write_text("", encoding="utf-8")

    yaml_text = (
        f"path: {out_root.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: ball\n"
    )
    (out_root / "data.yaml").write_text(yaml_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="1-click soccer ball annotator (YOLO + WASB exports).")
    parser.add_argument("--train-clip", action="append", default=[], help="Training clip path (strictly separate from val!).")
    parser.add_argument("--val-clip", action="append", default=[], help="Validation clip path (unseen by training!).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/ball_finetune_dataset"))
    parser.add_argument("--step", type=int, default=6, help="Extract every Nth frame.")
    parser.add_argument("--max-per-clip", type=int, default=80, help="Max frames extracted per clip.")
    parser.add_argument("--box-px", type=int, default=16, help="Default ball bbox width/height in pixels for YOLO.")
    args = parser.parse_args()

    clips: list[tuple[str, Path]] = [("train", Path(p)) for p in args.train_clip] + [("val", Path(p)) for p in args.val_clip]
    if not clips:
        raise SystemExit("Provide --train-clip and --val-clip paths (strict clip-level split).")

    raw_items: list[tuple[str, str, int, Path]] = []
    for split, vp in clips:
        if not vp.is_file():
            raise SystemExit(f"Video not found: {vp}")
        # Prevent filename collisions when multiple job clips are all named `source.mp4` / `source.mkv`!
        clip_tag = f"{vp.parent.name}_{vp.stem}" if vp.stem.lower() == "source" else vp.stem
        extracted = _extract_frames(vp, args.out_dir / "raw_frames" / clip_tag, step=args.step, max_frames=args.max_per_clip, clip_tag=clip_tag)
        for fi, fp in extracted:
            raw_items.append((split, clip_tag, fi, fp))

    state_file = args.out_dir / "progress.json"
    saved_map: dict[str, dict] = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    records: list[dict] = []
    idx = 0
    click_pos: list[tuple[int, int] | None] = [None]

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_pos[0] = (int(x), int(y))

    win = "New Galacticos Ball Labeler (Click=Ball | Space/N=NoBall | B=Back | Q=Save&Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    try:
        while 0 <= idx < len(raw_items):
            split, stem, fi, fp = raw_items[idx]
            im = cv2.imread(str(fp))
            if im is None:
                idx += 1
                continue
            ih, iw = im.shape[:2]
            vis = im.copy()
            prev = saved_map.get(str(fp))
            if prev and int(prev["visibility"]) == 1:
                cv2.circle(vis, (int(prev["x"]), int(prev["y"])), 12, (0, 255, 0), 2)
            txt = f"[{idx+1}/{len(raw_items)}] {split.upper()} | {stem} f={fi} | Click=Ball  Space/N=NoBall  B=Back  Q=Quit"
            cv2.rectangle(vis, (0, 0), (iw, 34), (15, 20, 28), -1)
            cv2.putText(vis, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 255, 77), 1, cv2.LINE_AA)
            cv2.imshow(win, vis)
            click_pos[0] = None

            while True:
                key = cv2.waitKey(25) & 0xFF
                if click_pos[0] is not None:
                    bx, by = click_pos[0]
                    saved_map[str(fp)] = {"clip": stem, "frame_idx": fi, "image_path": str(fp), "visibility": 1, "x": bx, "y": by, "width": iw, "height": ih, "split": split}
                    idx += 1
                    break
                if key in (ord(" "), ord("n"), ord("N")):
                    saved_map[str(fp)] = {"clip": stem, "frame_idx": fi, "image_path": str(fp), "visibility": 0, "x": 0, "y": 0, "width": iw, "height": ih, "split": split}
                    idx += 1
                    break
                if key in (ord("b"), ord("B")):
                    idx = max(0, idx - 1)
                    break
                if key in (ord("q"), ord("Q"), 27):
                    idx = len(raw_items)
                    break
    finally:
        cv2.destroyAllWindows()

    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(saved_map, indent=2), encoding="utf-8")
    records = list(saved_map.values())
    if records:
        _write_exports(records, args.out_dir, box_px=args.box_px)
        pos = sum(1 for r in records if int(r["visibility"]) == 1)
        neg = len(records) - pos
        print(f"Saved {len(records)} labels ({pos} ball, {neg} hard-negative) to {args.out_dir}")


if __name__ == "__main__":
    main()

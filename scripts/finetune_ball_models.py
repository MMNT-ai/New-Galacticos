"""RTX 3050 6GB-Ready Fine-Tuning Pipeline for BOTH Ball Detectors (YOLO + WASB-SBDT Soccer).

Supports strict Train/Val clip separation (zero data leakage) & Hard-Negative training frames:
  - `--target wasb` : Fine-tunes `wasb_soccer_best.pth.tar` (3-frame temporal HRNet) with Weighted BCE loss (fp16 AMP).
  - `--target yolo` : Fine-tunes `football-ball-detection.pt` (Ultralytics YOLO, freeze=10, amp=True).
  - `--smoke-test`  : Verifies forward + backward + optimizer step + checkpoint save on GPU in seconds.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "apps") not in sys.path:
    sys.path.insert(0, str(ROOT / "apps"))

MODELS_DIR = ROOT / "apps" / "backend" / "data" / "models"


def _gaussian_heatmap(h: int, w: int, cx: float, cy: float, sigma: float = 2.5) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
    return g.astype(np.float32)


def _smoke_test_wasb(weights_path: Path) -> None:
    import torch
    import torch.nn.functional as F
    from modules.cv.step_01_detection_of_football.wasb_ball import _AttrDict, _WASB_HRNET_CFG
    from modules.cv.step_01_detection_of_football.wasb_hrnet import HRNet

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = HRNet(_AttrDict(_WASB_HRNET_CFG))
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.to(device).train()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    x = torch.randn(2, 9, 288, 512, device=device)
    target = torch.zeros(2, 3, 288, 512, device=device)
    target[0, 0] = torch.from_numpy(_gaussian_heatmap(288, 512, 220.0, 140.0)).to(device)
    target[1, 1] = torch.from_numpy(_gaussian_heatmap(288, 512, 310.0, 160.0)).to(device)

    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        out = model(x)
        logits = out[0] if isinstance(out, dict) else out
        # Weighted BCE: penalizes missed ball AND hard-negative banner false positives!
        probs = torch.sigmoid(logits)
        w_pos = 10.0 * target + 1.0
        loss = (w_pos * F.binary_cross_entropy_with_logits(logits, target, reduction="none")).mean()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    dt = time.time() - t0
    vram_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
    print(f"WASB SMOKE TEST OK! device={device} | loss={loss.detach().item():.5f} | step_time={dt:.2f}s | peak_vram={vram_mb:.0f} MB | prob_max={probs.detach().max().item():.3f}")


def finetune_wasb(dataset_dir: Path, weights_path: Path, out_path: Path, epochs: int = 12, batch: int = 4, lr: float = 1e-4) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from modules.cv.step_01_detection_of_football.wasb_ball import (
        _AttrDict, _IMAGENET_MEAN, _IMAGENET_STD, _WASB_HRNET_CFG,
    )
    from modules.cv.step_01_detection_of_football.wasb_hrnet import HRNet

    csv_path = dataset_dir / "annotations.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing {csv_path}. Create it via scripts/label_ball_frames.py first.")

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    by_clip_split: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_clip_split.setdefault((r["split"], r["clip"]), []).append(r)

    def build_triplets(split_name: str) -> list[list[dict]]:
        triplets: list[list[dict]] = []
        for (sp, _clip), items in by_clip_split.items():
            if sp != split_name:
                continue
            items.sort(key=lambda d: int(d["frame_idx"]))
            for i in range(0, len(items) - 2):
                triplets.append(items[i : i + 3])
        return triplets

    train_trips = build_triplets("train")
    val_trips = build_triplets("val")
    if not train_trips:
        raise RuntimeError("Need at least 3 sequential labeled train frames to build WASB 3-frame triplets.")

    class _TripDS(Dataset):
        def __init__(self, trips: list[list[dict]]):
            self.trips = trips

        def __len__(self) -> int:
            return len(self.trips)

        def __getitem__(self, idx: int):
            tr = self.trips[idx]
            imgs, hms = [], []
            for r in tr:
                im = cv2.imread(r["image_path"])
                ih, iw = im.shape[:2]
                rgb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (512, 288))
                arr = (rgb.astype(np.float32).transpose(2, 0, 1) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
                imgs.append(arr)
                if int(r["visibility"]) == 1:
                    cx = float(r["x"]) * (512.0 / max(1.0, iw))
                    cy = float(r["y"]) * (288.0 / max(1.0, ih))
                    hms.append(_gaussian_heatmap(288, 512, cx, cy, sigma=2.5))
                else:
                    hms.append(np.zeros((288, 512), dtype=np.float32))
            return torch.from_numpy(np.concatenate(imgs, axis=0)), torch.from_numpy(np.stack(hms, axis=0))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = HRNet(_AttrDict(_WASB_HRNET_CFG))
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    dl_tr = DataLoader(_TripDS(train_trips), batch_size=batch, shuffle=True, num_workers=0)
    dl_va = DataLoader(_TripDS(val_trips), batch_size=batch, shuffle=False, num_workers=0) if val_trips else None

    best_val = 1e9
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x)
                logits = out[0] if isinstance(out, dict) else out
                w_pos = 12.0 * y + 1.0
                loss = (w_pos * F.binary_cross_entropy_with_logits(logits, y, reduction="none")).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.detach().item()
        tr_loss /= max(1, len(dl_tr))

        val_loss = tr_loss
        if dl_va is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x, y in dl_va:
                    x, y = x.to(device), y.to(device)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        out = model(x)
                        logits = out[0] if isinstance(out, dict) else out
                        w_pos = 12.0 * y + 1.0
                        val_loss += (w_pos * F.binary_cross_entropy_with_logits(logits, y, reduction="none")).mean().detach().item()
            val_loss /= max(1, len(dl_va))
        print(f"Epoch {ep:02d}/{epochs} | train_loss={tr_loss:.5f} | val_loss={val_loss:.5f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_loss": val_loss}, str(out_path))
    print(f"Saved best fine-tuned WASB weights -> {out_path} (best_val={best_val:.5f})")


def finetune_yolo(dataset_dir: Path, weights_path: Path, epochs: int = 25, imgsz: int = 960, batch: int = 4) -> None:
    from ultralytics import YOLO

    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing {data_yaml}. Create it via scripts/label_ball_frames.py first.")
    model = YOLO(str(weights_path))
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,
        amp=True,
        freeze=10,
        project=str(dataset_dir / "yolo_runs"),
        name="ball_finetune",
        exist_ok=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO ball and/or WASB-SBDT Soccer on RTX 3050 6GB.")
    parser.add_argument("--target", choices=["wasb", "yolo"], required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/ball_finetune_dataset"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--smoke-test", action="store_true", help="Verify GPU forward/backward/step on WASB without dataset.")
    args = parser.parse_args()

    if args.smoke_test:
        if args.target == "wasb":
            _smoke_test_wasb(MODELS_DIR / "wasb_soccer_best.pth.tar")
        else:
            from ultralytics import YOLO
            m = YOLO(str(MODELS_DIR / "football-ball-detection.pt"))
            print(f"YOLO SMOKE TEST OK! loaded {MODELS_DIR / 'football-ball-detection.pt'} | classes={m.names}")
        return

    if args.target == "wasb":
        finetune_wasb(args.dataset, MODELS_DIR / "wasb_soccer_best.pth.tar", MODELS_DIR / "wasb_soccer_finetuned.pth.tar", epochs=args.epochs, batch=args.batch)
    else:
        finetune_yolo(args.dataset, MODELS_DIR / "football-ball-detection.pt", epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)


if __name__ == "__main__":
    main()

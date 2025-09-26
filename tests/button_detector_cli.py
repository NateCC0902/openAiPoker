#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path
from PIL import Image

# Add src to path to import button_detector
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vision.button_detector import load_button_config, detect_button_position, overlay_button_detection


def iter_images(p: Path):
    if p.is_file():
        yield p
        return
    for f in sorted(p.rglob("*")):
        if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            yield f


def main():
    ap = argparse.ArgumentParser(description="Run button detector on images/folders and save overlays")
    ap.add_argument("input", nargs="?", default="tests/debug/imgs", help="Image file or folder")
    ap.add_argument("--out", default="tests/debug/out_buttons", help="Output folder for overlays")
    args = ap.parse_args()

    cfg = load_button_config()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, img_path in enumerate(iter_images(Path(args.input))):
        try:
            img = Image.open(img_path)
        except Exception as e:
            print(f"skip {img_path}: {e}")
            continue
        
        result = detect_button_position(img, cfg)

        # summarize
        button_player = result.get("button_player", "None")
        positions_with_button = [p["name"] for p in result["positions"] if p["has_button"]]
        print(f"{img_path.name}: Button at {button_player} | Detected in: {positions_with_button}")

        # overlay
        ov = overlay_button_detection(img.copy(), result)
        ov.save(out_dir / f"button_{i:03d}_{img_path.stem}.png")


if __name__ == "__main__":
    main()
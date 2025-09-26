#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path
from PIL import Image

# Add src to path to import card_detector
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vision.card_detector import load_theme, detect_cards, detect_board_cards, detect_hero_cards, overlay_slots, overlay_slots_with_glyphs


def iter_images(p: Path):
    if p.is_file():
        yield p
        return
    for f in sorted(p.rglob("*")):
        if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            yield f


def main():
    ap = argparse.ArgumentParser(description="Run card detector on images/folders and save overlays")
    ap.add_argument("input", nargs="?", default="tests/debug/imgs", help="Image file or folder")
    ap.add_argument("--out", default="tests/debug/out_cards", help="Output folder for overlays")
    ap.add_argument("--glyphs", action="store_true", help="Show rank and suit boxes")
    ap.add_argument("--mode", choices=["all", "board", "hero"], default="all", 
                    help="Detection mode: all cards, board only, or hero only")
    args = ap.parse_args()

    cfg = load_theme()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, img_path in enumerate(iter_images(Path(args.input))):
        try:
            img = Image.open(img_path)
        except Exception as e:
            print(f"skip {img_path}: {e}")
            continue
            
        # Use appropriate detection function based on mode
        if args.mode == "board":
            result = detect_board_cards(img, cfg)
            mode_suffix = "_board"
        elif args.mode == "hero":
            result = detect_hero_cards(img, cfg)
            mode_suffix = "_hero"
        else:
            result = detect_cards(img, cfg)
            mode_suffix = ""

        # summarize - now includes reason for debugging hybrid approach
        cards = [f"{s['name']}={s['card']}({s['state']},{s['conf']:.2f},{s.get('reason', '')})" for s in result["slots"]]
        print(f"{img_path.name} ({args.mode}): " + ", ".join(cards))

        # overlay
        if args.glyphs:
            ov = overlay_slots_with_glyphs(img.copy(), result, cfg)
            ov.save(out_dir / f"cards_{i:03d}_{img_path.stem}{mode_suffix}_glyphs.png")
        else:
            ov = overlay_slots(img.copy(), result)
            ov.save(out_dir / f"cards_{i:03d}_{img_path.stem}{mode_suffix}.png")


if __name__ == "__main__":
    main()


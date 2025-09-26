#!/usr/bin/env python3

import os
import sys
from pathlib import Path
from PIL import Image

# Add src to path to import turn_detector
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vision.turn_detector import detect_turn, overlay_roi, load_config, _compute_roi_box


def main():
    # Set up directories
    input_dir = Path(__file__).parent / "debug" / "imgs"
    output_dir = Path(__file__).parent / "debug" / "out"

    # Create output directory if it doesn't exist
    output_dir.mkdir(exist_ok=True)
    
    if not input_dir.exists():
        print(f"Input directory not found: {input_dir}")
        return
    
    # Get all image files
    image_files = list(input_dir.glob("*.png")) + list(input_dir.glob("*.jpg"))
    
    if not image_files:
        print(f"No image files found in {input_dir}")
        return
    
    print(f"Processing {len(image_files)} images from {input_dir}")
    print(f"Output will be saved to {output_dir}")
    
    # Load turn detector config from config/turn_detector.json
    config_path = Path(__file__).parent.parent / "config" / "turn_detector.json"
    config = load_config(config_path)
    
    for i, img_path in enumerate(sorted(image_files)):
        try:
            # Load image
            image = Image.open(img_path)
            
            # Detect turn
            detection = detect_turn(image, config)
            
            # Create overlay with both ROI and typing bet amount box
            overlay_img = overlay_roi(image, detection)
            
            # Add all button overlays
            from PIL import ImageDraw
            w, h = image.size
            draw = ImageDraw.Draw(overlay_img)
            
            # Typing bet amount box (blue)
            bet_x, bet_y, bet_w, bet_h = _compute_roi_box(w, h, config.typing_bet_amount)
            draw.rectangle([bet_x, bet_y, bet_x + bet_w, bet_y + bet_h], outline=(0, 0, 255), width=2)
            
            # Fold button (red)
            fold_x, fold_y, fold_w, fold_h = _compute_roi_box(w, h, config.fold_button)
            draw.rectangle([fold_x, fold_y, fold_x + fold_w, fold_y + fold_h], outline=(255, 0, 0), width=2)
            
            # Check button (green)
            check_x, check_y, check_w, check_h = _compute_roi_box(w, h, config.check_button)
            draw.rectangle([check_x, check_y, check_x + check_w, check_y + check_h], outline=(0, 255, 0), width=2)
            
            # Raise button (yellow)
            raise_x, raise_y, raise_w, raise_h = _compute_roi_box(w, h, config.raise_button)
            draw.rectangle([raise_x, raise_y, raise_x + raise_w, raise_y + raise_h], outline=(255, 255, 0), width=2)
            
            # Save result
            output_filename = f"turn_detect_{i:03d}_{img_path.name}"
            output_path = output_dir / output_filename
            overlay_img.save(output_path)
            
            # Print results
            is_turn = detection["is_my_turn"]
            confidence = detection["confidence"]
            reason = detection["reason"]
            active_ratio = detection["active_ratio"]
            
            print(f"{i+1:3d}/{len(image_files)} {img_path.name}: "
                  f"Turn={is_turn} Confidence={confidence:.3f} "
                  f"Reason={reason} ActiveRatio={active_ratio:.3f}")
                  
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    
    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
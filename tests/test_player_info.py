#!/usr/bin/env python3

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image
from src.vision.player_info import detect_player_info, load_player_config, overlay_player_detection


def setup_debug_dir():
    """Create debug output directory if it doesn't exist."""
    debug_dir = Path(__file__).parent / "debug" / "playerinfo"
    debug_dir.mkdir(parents=True, exist_ok=True)
    return debug_dir


def test_with_real_images():
    """Test player detection with real poker table images from debug/imgs."""
    debug_imgs_dir = Path("tests/debug/imgs")
    
    if not debug_imgs_dir.exists():
        print(f"No debug images directory found at {debug_imgs_dir}")
        return
    
    # Find PNG images
    image_files = list(debug_imgs_dir.glob("*.png"))
    if not image_files:
        print(f"No PNG images found in {debug_imgs_dir}")
        return
    
    # Load config
    config = load_player_config()
    print(f"Loaded config with {len(config.player_boxes)} player positions")
    
    debug_dir = setup_debug_dir()
    
    # Test with ALL images
    for i, img_path in enumerate(image_files):
        print(f"Processing {i+1}/{len(image_files)}: {img_path.name}")
        
        try:
            # Load and process image
            image = Image.open(img_path)
            result = detect_player_info(image, config)
            
            # Save only overlay image with boxes
            filename_prefix = f"boxes_{i:03d}_{img_path.stem}"
            overlay_img = overlay_player_detection(image, result)
            overlay_path = debug_dir / f"{filename_prefix}.png"
            overlay_img.save(overlay_path)
            print(f"Saved: {overlay_path}")
            
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    
    print(f"\nProcessed {len(image_files)} images. Overlay images saved to: {debug_dir}")


if __name__ == "__main__":
    test_with_real_images()
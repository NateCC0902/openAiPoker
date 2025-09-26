#!/usr/bin/env python3

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image, ImageDraw, ImageFont


def setup_grid_dir():
    """Create grid output directory if it doesn't exist."""
    grid_dir = Path(__file__).parent / "debug" / "grid"
    grid_dir.mkdir(parents=True, exist_ok=True)
    return grid_dir


def draw_grid_lines(image: Image.Image) -> Image.Image:
    """Draw grid lines with numbers on the image."""
    img = image.copy()
    draw = ImageDraw.Draw(img)
    width, height = img.size
    
    # Try to use a built-in font, fallback to default if not available
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 12)
        except:
            font = ImageFont.load_default()
    
    # Add 0.05 interval lines (thinner, different color)
    fine_color = (255, 192, 203)  # Light pink for 0.05 intervals
    for i in range(1, 20):  # 0.05, 0.10, 0.15, etc.
        if i % 2 == 0:  # Skip 0.10, 0.20, etc. (will be drawn as cyan)
            continue
        rel_val = i * 0.05
        rel_x = int(width * rel_val)
        rel_y = int(height * rel_val)
        
        # Vertical fine lines
        draw.line([(rel_x, 0), (rel_x, height)], fill=fine_color, width=1)
        
        # Horizontal fine lines
        draw.line([(0, rel_y), (width, rel_y)], fill=fine_color, width=1)
    
    # Add relative coordinate markers (every 10%)
    rel_color = (0, 255, 255)  # Cyan for 0.1 intervals
    for i in range(1, 10):
        rel_x = int(width * i / 10)
        rel_y = int(height * i / 10)
        
        # Vertical relative lines
        draw.line([(rel_x, 0), (rel_x, height)], fill=rel_color, width=1)
        draw.text((rel_x + 2, 5), f"{i/10:.1f}", fill=rel_color, font=font)
        
        # Horizontal relative lines
        draw.line([(0, rel_y), (width, rel_y)], fill=rel_color, width=1)
        draw.text((5, rel_y + 2), f"{i/10:.1f}", fill=rel_color, font=font)
    
    # Add legend
    draw.text((width // 2 - 80, 5), "Cyan = 0.1 intervals", fill=rel_color, font=font)
    draw.text((width // 2 - 80, 20), "Pink = 0.05 intervals", fill=fine_color, font=font)
    
    return img


def create_grid_helper():
    """Create grid helper images for the first 3 poker table images."""
    debug_imgs_dir = Path("tests/debug/imgs")
    
    if not debug_imgs_dir.exists():
        print(f"No debug images directory found at {debug_imgs_dir}")
        return
    
    # Find PNG images
    image_files = list(debug_imgs_dir.glob("*.png"))
    if not image_files:
        print(f"No PNG images found in {debug_imgs_dir}")
        return
    
    grid_dir = setup_grid_dir()
    print(f"Creating grid helper images for first 3 poker table images...")
    
    # Process first 3 images
    for i, img_path in enumerate(image_files[:3]):
        print(f"Processing {i+1}/3: {img_path.name}")
        
        try:
            # Load image
            image = Image.open(img_path)
            print(f"  Image size: {image.size}")
            
            # Create grid overlay
            grid_img = draw_grid_lines(image)
            
            # Save grid image
            grid_filename = f"grid_{i:03d}_{img_path.stem}.png"
            grid_path = grid_dir / grid_filename
            grid_img.save(grid_path)
            print(f"  Saved: {grid_path}")
            
            # Print helpful coordinate info
            width, height = image.size
            print(f"  Absolute coordinates: 0,0 to {width},{height}")
            print(f"  Relative coordinates: 0.0,0.0 to 1.0,1.0")
            print(f"  Center point: abs({width//2},{height//2}) = rel(0.5,0.5)")
            print()
            
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    
    print("Grid helper images created!")
    print(f"Output directory: {grid_dir}")
    print("\nHow to use:")
    print("1. Open the grid images to see pixel coordinates")
    print("2. Red lines = 50px grid with absolute coordinates")
    print("3. Cyan lines = 0.1 relative coordinate intervals")
    print("4. Use relative coordinates (0.0-1.0) in your config file")
    print("5. Example: if you see a player name at pixel (400,150) on a 1000x800 image")
    print("   Convert to relative: x=400/1000=0.4, y=150/800=0.1875")


if __name__ == "__main__":
    create_grid_helper()
#!/usr/bin/env python3
"""Debug script to examine why Js card isn't being detected."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from PIL import Image
from src.vision.card_detector import load_theme, _rel_box, _classify_hero_card_presence, _detect_suit_proven_method, _subbox
from src.vision.ocr_utils import preprocess_hero_card_for_ocr, extract_text_from_region

def debug_js_detection():
    # Load the test image with Js
    image_path = "tests/debug/imgs/vision_table_NLH_Yellow_04_-_0_01___0_02_1755816500.png"
    image = Image.open(image_path)
    
    # Load theme config
    theme = load_theme("config/card_detector.json")
    
    W, H = image.size
    
    # Focus on hero2 slot (should be Js)
    slot = theme.hero[1]  # hero2
    print(f"Debugging {slot.name} (Expected: Js)")
    
    # Calculate slot coordinates
    sx, sy, sw, sh = _rel_box(W, H, slot.x, slot.y, slot.w, slot.h)
    slot_crop = image.crop((sx, sy, sx + sw, sy + sh))
    
    debug_dir = Path("debug_js")
    debug_dir.mkdir(exist_ok=True)
    slot_crop.save(debug_dir / "js_slot.png")
    print(f"Slot crop saved: {slot_crop.size}")
    
    # Test hero card presence detection
    kind, kind_conf = _classify_hero_card_presence(slot_crop, (sx, sy, sw, sh), slot)
    print(f"Card presence: {kind} (confidence: {kind_conf:.2f})")
    
    # Test suit detection directly
    x, y, w, h = (sx, sy, sw, sh)
    sbox = _subbox((sx, sy, sw, sh), slot.suit_box)
    suit_region = slot_crop.crop((sbox[0]-sx, sbox[1]-sy, sbox[0]-sx+sbox[2], sbox[1]-sy+sbox[3]))
    suit_region.save(debug_dir / "js_suit_region.png")
    
    detected_suit = _detect_suit_proven_method(suit_region)
    print(f"Suit detection: '{detected_suit}'")
    
    # Debug suit region HSV values
    try:
        import cv2
        suit_array = np.array(suit_region)
        suit_bgr = cv2.cvtColor(suit_array, cv2.COLOR_RGB2BGR)
        suit_hsv = cv2.cvtColor(suit_bgr, cv2.COLOR_BGR2HSV)
        mean_h = np.mean(suit_hsv[:,:,0])
        mean_s = np.mean(suit_hsv[:,:,1])  
        mean_v = np.mean(suit_hsv[:,:,2])
        
        print(f"Suit region HSV: H={mean_h:.1f}, S={mean_s:.1f}, V={mean_v:.1f}")
        
        # Check spades criteria manually
        spades_criteria = {
            'h_ranges': [(65, 80)],
            's_max': 15,
            'v_max': 45
        }
        
        h_match = any(h_min <= mean_h <= h_max for h_min, h_max in spades_criteria['h_ranges'])
        s_match = mean_s <= spades_criteria['s_max']
        v_match = mean_v <= spades_criteria['v_max']
        
        print(f"Spades criteria check:")
        print(f"  H in range (65-80): {h_match}")
        print(f"  S <= 15: {s_match}")
        print(f"  V <= 45: {v_match}")
        print(f"  All match: {h_match and s_match and v_match}")
        
    except ImportError:
        print("CV2 not available for suit HSV analysis")
    
    # Test variance calculation manually
    try:
        import cv2
        slot_array = np.array(slot_crop)
        slot_bgr = cv2.cvtColor(slot_array, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
        variance = np.var(gray)
        
        # Check color characteristics
        hsv = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2HSV)
        mean_v = np.mean(hsv[:,:,2])  # Brightness
        mean_s = np.mean(hsv[:,:,1])  # Saturation
        
        print(f"Variance: {variance:.2f}")
        print(f"Mean brightness (V): {mean_v:.2f}")
        print(f"Mean saturation (S): {mean_s:.2f}")
        
        # Calculate threshold used by hero detection
        base_threshold = 800
        if mean_s < 50 and mean_v < 100:
            variance_threshold = base_threshold * 0.6
            print(f"Black card threshold: {variance_threshold:.2f}")
        elif mean_s < 100:
            variance_threshold = base_threshold * 0.8
            print(f"Low sat threshold: {variance_threshold:.2f}")
        else:
            variance_threshold = base_threshold
            print(f"Color card threshold: {variance_threshold:.2f}")
            
        print(f"Variance > threshold? {variance > variance_threshold}")
        
    except ImportError:
        print("CV2 not available for variance analysis")
    
    # Test OCR preprocessing
    if detected_suit:
        print(f"\nTesting OCR preprocessing for Js...")
        preprocessed_images = preprocess_hero_card_for_ocr(slot_crop)
        
        for method_name, processed_img in preprocessed_images:
            processed_img.save(debug_dir / f"js_{method_name.replace(' ', '_').replace('+', '_')}.png")
            
            # Try OCR
            result = extract_text_from_region(processed_img, (0, 0, processed_img.width, processed_img.height))
            raw_text = result.get('text', '').strip()
            print(f"  {method_name}: '{raw_text}'")
            
            if raw_text:
                break  # Stop at first success
    else:
        print("Suit detection failed, skipping OCR test")

if __name__ == "__main__":
    debug_js_detection()
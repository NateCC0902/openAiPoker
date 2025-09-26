from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from .ocr_utils import extract_text_from_region


# ---------------- Config models ----------------

@dataclass
class GlyphBox:
    # relative to slot box
    x: float
    y: float
    w: float
    h: float


@dataclass
class Slot:
    name: str
    x: float
    y: float
    w: float
    h: float
    rank_box: GlyphBox
    suit_box: GlyphBox


@dataclass
class ThemeConfig:
    board: List[Slot]
    hero: List[Slot]
    opponents: List[Slot]
    # Original reliable thresholds from old method
    face_white_v_min: int = 200
    face_white_s_max: int = 50
    back_s_min: int = 110
    back_v_min: int = 80
    presence_min_ratio: float = 0.04
    template_root: str = "assets/templates/ggpoker"


def _slot_from_dict(d: Dict[str, Any]) -> Slot:
    rb = d.get("rank_box", {})
    sb = d.get("suit_box", {})
    return Slot(
        name=d["name"], x=d["x"], y=d["y"], w=d["w"], h=d["h"],
        rank_box=GlyphBox(**rb), suit_box=GlyphBox(**sb)
    )


def load_theme(config_path: str | Path = "config/card_detector.json") -> ThemeConfig:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        board = [_slot_from_dict(s) for s in data.get("board", [])]
        hero = [_slot_from_dict(s) for s in data.get("hero", [])]
        opponents = [_slot_from_dict(s) for s in data.get("opponents", [])]
        return ThemeConfig(
            board=board,
            hero=hero,
            opponents=opponents,
            face_white_v_min=int(data.get("face_white_v_min", 200)),
            face_white_s_max=int(data.get("face_white_s_max", 50)),
            back_s_min=int(data.get("back_s_min", 110)),
            back_v_min=int(data.get("back_v_min", 80)),
            presence_min_ratio=float(data.get("presence_min_ratio", 0.04)),
            template_root=str(data.get("template_root", "assets/templates/ggpoker")),
        )
    except FileNotFoundError:
        # Provide a minimal default with empty slots
        return ThemeConfig(board=[], hero=[], opponents=[])


# ---------------- Utilities ----------------

def _rel_box(img_w: int, img_h: int, x: float, y: float, w: float, h: float) -> Tuple[int, int, int, int]:
    rx = int(round(x * img_w))
    ry = int(round(y * img_h))
    rw = max(1, int(round(w * img_w)))
    rh = max(1, int(round(h * img_h)))
    return rx, ry, rw, rh


def _subbox(abs_box: Tuple[int, int, int, int], gb: GlyphBox) -> Tuple[int, int, int, int]:
    x, y, w, h = abs_box
    sx = x + int(round(gb.x * w))
    sy = y + int(round(gb.y * h))
    sw = max(1, int(round(gb.w * w)))
    sh = max(1, int(round(gb.h * h)))
    return sx, sy, sw, sh


def _ensure_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img


def _pil_to_hsv_np(img: Image.Image) -> np.ndarray:
    return np.array(_ensure_rgb(img).convert("HSV"), dtype=np.uint8)




# ---------------- Core detection ----------------

def _classify_hero_card_presence(slot_img: Image.Image, slot_box: Tuple[int, int, int, int], slot: Slot) -> Tuple[str, float]:
    """Hero-specific card detection that handles black cards better."""
    try:
        import cv2
    except ImportError:
        return "empty", 0.0
    
    # Convert PIL to CV2 format
    slot_array = np.array(slot_img)
    slot_bgr = cv2.cvtColor(slot_array, cv2.COLOR_RGB2BGR)
    
    # Multiple detection methods for hero cards
    gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
    variance = np.var(gray)
    
    # Hero cards need more sensitive detection for black cards
    base_threshold = 800  # Lower than board cards (1000)
    
    # Check color characteristics
    hsv = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2HSV)
    mean_v = np.mean(hsv[:,:,2])  # Brightness
    mean_s = np.mean(hsv[:,:,1])  # Saturation
    
    # Adjust threshold based on card color characteristics
    if mean_s < 50 and mean_v < 100:  # Black cards (spades, clubs)
        variance_threshold = base_threshold * 0.6  # Much lower for black cards
    elif mean_s < 100:  # Low saturation cards
        variance_threshold = base_threshold * 0.8
    else:  # Colored cards (hearts, diamonds)
        variance_threshold = base_threshold
    
    # Check variance first
    if variance > variance_threshold:
        # Also verify with suit detection as backup
        x, y, w, h = slot_box
        sbox = _subbox(slot_box, slot.suit_box)
        suit_region = slot_img.crop((sbox[0]-x, sbox[1]-y, sbox[0]-x+sbox[2], sbox[1]-y+sbox[3]))
        
        detected_suit = _detect_suit_proven_method(suit_region)
        if detected_suit:
            return "face", min(1.0, variance / 3000.0)  # Higher confidence normalization
        else:
            # High variance but no suit - could still be a card, be more lenient for heroes
            return "face", max(0.3, variance / 5000.0)  # Give it a chance
    else:
        # Try suit detection anyway for very low variance black cards
        x, y, w, h = slot_box
        sbox = _subbox(slot_box, slot.suit_box)  
        suit_region = slot_img.crop((sbox[0]-x, sbox[1]-y, sbox[0]-x+sbox[2], sbox[1]-y+sbox[3]))
        
        detected_suit = _detect_suit_proven_method(suit_region)
        if detected_suit:
            return "face", 0.4  # Lower confidence but still detected
        else:
            return "empty", 1.0 - (variance / variance_threshold)


def _classify_slot_face_state_by_variance(slot_img: Image.Image, slot_box: Tuple[int, int, int, int], slot: Slot, cfg: ThemeConfig) -> Tuple[str, float]:
    """Return (kind, confidence) where kind ∈ {empty, face, back}.
    
    Uses your proven variance-based detection method for card presence.
    """
    try:
        import cv2
    except ImportError:
        # Fallback to old method if cv2 not available
        return "empty", 0.0
    
    # Convert PIL to CV2 format
    slot_array = np.array(slot_img)
    slot_bgr = cv2.cvtColor(slot_array, cv2.COLOR_RGB2BGR)
    
    # Use variance-based detection (your proven method)
    gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
    variance = np.var(gray)
    
    # Your empirically determined threshold
    variance_threshold = 1000
    
    if variance > variance_threshold:
        # Variance suggests card presence, but verify with suit detection
        x, y, w, h = slot_box
        sbox = _subbox(slot_box, slot.suit_box)
        suit_region = slot_img.crop((sbox[0]-x, sbox[1]-y, sbox[0]-x+sbox[2], sbox[1]-y+sbox[3]))
        
        # Use your proven suit detection as final authority
        detected_suit = _detect_suit_proven_method(suit_region)
        if detected_suit:
            return "face", min(1.0, variance / 5000.0)  # Normalize variance to confidence
        else:
            # High variance but no suit detected = likely false positive from UI/texture
            # Your proven method has 100% accuracy, so trust it over variance
            return "empty", 0.5  # Medium confidence that it's empty
    else:
        return "empty", 1.0 - (variance / variance_threshold)


def _classify_rank_suit_hybrid(slot_img: Image.Image, slot_box: Tuple[int, int, int, int], slot: Slot) -> Tuple[Optional[str], Optional[str], float]:
    """Return (rank, suit, confidence) using OCR for rank and your proven method for suit.
    
    This function should only be called after variance-based detection confirms a card exists.
    """
    x, y, w, h = slot_box
    
    # Use your proven suit detection method
    sbox = _subbox(slot_box, slot.suit_box)
    suit_region = slot_img.crop((sbox[0]-x, sbox[1]-y, sbox[0]-x+sbox[2], sbox[1]-y+sbox[3]))
    suit = _detect_suit_proven_method(suit_region)
    suit_conf = 0.95 if suit else 0.0  # High confidence in your proven method
    
    # OCR for rank detection
    rank = None
    rank_conf = 0.0
    
    if suit:  # Only try OCR if we detected a suit
        try:
            # For hero cards, use adaptive preprocessing based on our testing
            from .ocr_utils import preprocess_hero_card_for_ocr
            
            rank_candidates = []
            
            # Try multiple preprocessing methods
            preprocessed_images = preprocess_hero_card_for_ocr(slot_img)
            
            for method_name, processed_img in preprocessed_images:
                # Try OCR on preprocessed image
                result = extract_text_from_region(processed_img, (0, 0, processed_img.width, processed_img.height))
                raw_text = result.get('text', '').strip()
                
                if raw_text:
                    parsed_rank = _parse_rank(raw_text)
                    if parsed_rank:
                        # Higher confidence for methods that worked in our testing
                        confidence = 0.95 if method_name in ["High Contrast 2x", "Gray+Invert 2x", "Red Channel 2x", "Green Channel 2x", "Extreme Contrast 2x", "J-Optimized 3x"] else 0.8
                        rank_candidates.append((parsed_rank, confidence, f"{method_name}: '{raw_text}'"))
                        break  # Stop at first successful result
            
            # If preprocessing fails, try fallback methods
            if not rank_candidates:
                # Try rotation as final backup
                rotation_rank = try_rotation_ocr(slot_img, slot_name=slot.name)
                if rotation_rank:
                    rank_candidates.append((rotation_rank, 0.7, f"rotation: '{rotation_rank}'"))
            
            # Pick the best candidate
            if rank_candidates:
                rank, rank_conf, source = rank_candidates[0]
            else:
                rank = None
                rank_conf = 0.0
                
        except Exception:
            pass
    
    # Calculate combined confidence
    if rank and suit:
        confidence = min(rank_conf, suit_conf)
    elif suit:  # Suit detection is very reliable
        confidence = suit_conf * 0.8  # Slight reduction if no rank
    else:
        confidence = 0.0
        
    return rank, suit, float(confidence)


def try_rotation_ocr(slot_img: Image.Image, angles: List[float] = None, slot_name: str = None) -> Optional[str]:
    """Try OCR on rotated versions of the card image to handle angled hero cards.
    
    Args:
        slot_img: PIL Image of the card slot
        angles: List of rotation angles in degrees to try. Default: [-15, -10, -5, 5, 10, 15, -20, 20]
        
    Returns:
        Best detected rank or None if no rank found
    """
    from .ocr_utils import extract_text_from_region
    
    if angles is None:
        # Default angles based on slot position
        if slot_name == 'hero1':  # Left hero card
            angles = [-2]  # Fine-tuned angle
        elif slot_name == 'hero2':  # Right hero card  
            angles = [2]   # Fine-tuned angle
        else:
            # Fallback for unknown slots
            angles = [-15, 15]
    
    best_rank = None
    best_confidence = 0
    
    for angle in angles:
        try:
            # Rotate the image
            rotated_img = slot_img.rotate(angle, expand=True, fillcolor='white')
            
            # Try OCR on the rotated image
            result = extract_text_from_region(rotated_img, (0, 0, rotated_img.width, rotated_img.height))
            text = result.get('text', '').strip()
            
            if text:
                rank = _parse_rank(text)
                if rank:
                    # Enhanced confidence calculation
                    confidence = 1.0 / (len(text) + 1)  # Prefer shorter OCR results
                    
                    # Bonus for exact matches
                    if text.strip() == rank:
                        confidence += 0.5
                    
                    # Bonus for clean 10 detection
                    if rank == '10' and ('10' in text or '1O' in text):
                        confidence += 0.3
                        
                    if confidence > best_confidence:
                        best_rank = rank
                        best_confidence = confidence
                        
        except Exception:
            continue
    
    return best_rank


def _parse_rank(text: str) -> Optional[str]:
    """Parse card rank from OCR text, handling common OCR noise and errors."""
    if not text:
        return None
        
    text = text.upper().strip()
    
    # Handle common OCR mistakes and formats
    rank_map = {
        'A': 'A', 'ACE': 'A',
        '2': '2', 'TWO': '2', 
        '3': '3', 'THREE': '3',
        '4': '4', 'FOUR': '4',
        '5': '5', 'FIVE': '5',
        '6': '6', 'SIX': '6',
        '7': '7', 'SEVEN': '7',
        '8': '8', 'EIGHT': '8',
        '9': '9', 'NINE': '9',
        '10': '10', 'TEN': '10',
        'J': 'J', 'JACK': 'J',
        'Q': 'Q', 'QUEEN': 'Q',
        'K': 'K', 'KING': 'K'
    }
    
    # Special handling for J character OCR mistakes
    j_substitutions = {
        'I': 'J',    # I often misread as J
        'L': 'J',    # L often misread as J
        '1': 'J',    # 1 might be J in some fonts
        '|': 'J',    # Vertical line might be J
        'T': 'J',    # T might be J if partially visible
    }
    
    # Try direct lookup first
    if text in rank_map:
        return rank_map[text]
    
    # Check for J character substitutions first (since J is problematic)
    for ocr_char, real_rank in j_substitutions.items():
        if ocr_char in text or text == ocr_char:
            return real_rank
    
    # Handle OCR noise: look for valid ranks anywhere in the text
    # Check for 10 first (longest match) - handle common OCR mistakes for 10
    if '10' in text:
        return '10'
    # Common OCR mistakes for 10
    if '1O' in text or 'IO' in text or '1o' in text:
        return '10'
    
    # For multi-digit cases like "N4 2", find all digits and return the most likely one
    # Generally, the actual card rank appears more isolated or at the end
    digits_found = []
    for match in re.finditer(r'([A-Z0-9])', text):
        char = match.group(1)
        if char in ['A', 'K', 'Q', 'J', '9', '8', '7', '6', '5', '4', '3', '2']:
            # Add position info to help pick the best one
            digits_found.append((char, match.start()))
    
    if digits_found:
        # If multiple digits found, prefer the one that appears more isolated
        # For "N4 2", we want to prefer "2" over "4" 
        if len(digits_found) == 1:
            return digits_found[0][0]
        else:
            # Check context - prefer digits that appear after spaces or at word boundaries
            best_candidates = []
            for char, pos in digits_found:
                score = 0
                # Check if preceded by space or start of string
                if pos == 0 or text[pos-1] == ' ':
                    score += 2
                # Check if followed by space or end of string  
                if pos == len(text)-1 or pos < len(text)-1 and text[pos+1] == ' ':
                    score += 2
                # Prefer later positions (often the actual rank)
                score += pos * 0.1
                best_candidates.append((char, score))
            
            # Return the highest scoring candidate
            best_candidates.sort(key=lambda x: x[1], reverse=True)
            return best_candidates[0][0]
    
    # Fallback: look for single digit/letter ranks in order of likelihood
    possible_ranks = ['A', 'K', 'Q', 'J', '9', '8', '7', '6', '5', '4', '3', '2']
    
    for rank in possible_ranks:
        if rank in text:
            return rank
    
    return None




def _detect_suit_proven_method(suit_region: Image.Image) -> Optional[str]:
    """Your proven suit detection method with 100% accuracy."""
    try:
        import cv2
    except ImportError:
        return None
    
    # Convert PIL to CV2 format
    suit_array = np.array(suit_region)
    suit_bgr = cv2.cvtColor(suit_array, cv2.COLOR_RGB2BGR)
    
    # Convert to HSV color space
    hsv = cv2.cvtColor(suit_bgr, cv2.COLOR_BGR2HSV)
    mean_h = np.mean(hsv[:,:,0])
    mean_s = np.mean(hsv[:,:,1])  
    mean_v = np.mean(hsv[:,:,2])
    
    # Your proven HSV ranges from SOLUTION.md
    suit_ranges = {
        'h': {  # Hearts (Red)
            'h_ranges': [(0, 10), (170, 180)],  # Handle red wraparound
            's_min': 200,
            'v_min': 120
        },
        'd': {  # Diamonds (Blue)
            'h_ranges': [(100, 115)],
            's_min': 220,
            'v_min': 130
        },
        'c': {  # Clubs (Green)
            'h_ranges': [(60, 70)],
            's_min': 230,
            'v_min': 120
        },
        's': {  # Spades (Black)
            'h_ranges': [(65, 90)],  # Expanded range to include H=87.9
            's_max': 15,
            'v_max': 45
        }
    }
    
    # Test against each suit's criteria
    for suit, criteria in suit_ranges.items():
        # Check hue range(s)
        h_match = any(h_min <= mean_h <= h_max 
                     for h_min, h_max in criteria['h_ranges'])
        
        if h_match:
            if suit == 's':  # Black (spades)
                if mean_s <= criteria['s_max'] and mean_v <= criteria['v_max']:
                    return suit
            else:  # Colored suits  
                if mean_s >= criteria['s_min'] and mean_v >= criteria['v_min']:
                    return suit
    
    return None


def _infer_suit_from_color(card_img: Image.Image) -> Optional[str]:
    """Infer card suit from the dominant card color."""
    try:
        hsv = _pil_to_hsv_np(card_img)
        masks = _get_color_masks(hsv)
        
        # Count pixels for each suit
        color_counts = [
            (np.sum(masks['red']), 'h'),     # Hearts
            (np.sum(masks['blue']), 'd'),    # Diamonds  
            (np.sum(masks['green']), 'c'),   # Clubs
            (np.sum(masks['black']), 's')    # Spades
        ]
        
        dominant_count, dominant_suit = max(color_counts)
        total_pixels = card_img.width * card_img.height
        
        if dominant_count > total_pixels * 0.02:
            return dominant_suit
        
    except Exception:
        pass
        
    return None


def _classify_rank_suit(slot_img: Image.Image, slot_box: Tuple[int, int, int, int], slot: Slot, tpl_root: Path) -> Tuple[Optional[str], Optional[str], float]:
    """Return (rank, suit, confidence). Uses hybrid approach - OCR for rank, color for suit."""
    return _classify_rank_suit_hybrid(slot_img, slot_box, slot)


def _process_board_slot(slot: Slot, image: Image.Image, theme: ThemeConfig) -> Dict[str, Any]:
    """Process a board card slot. Board cards are always face-up or empty (showing table)."""
    img = _ensure_rgb(image)
    W, H = img.size
    tpl_root = Path(theme.template_root)
    
    sx, sy, sw, sh = _rel_box(W, H, slot.x, slot.y, slot.w, slot.h)
    crop = img.crop((sx, sy, sx + sw, sy + sh))
    kind, kind_conf = _classify_slot_face_state_by_variance(crop, (sx, sy, sw, sh), slot, theme)
    
    # Board cards: only face or empty (no backs)  
    if kind == "face" and kind_conf > 0.3:  # Only process if confident about card presence
        rank, suit, clf_conf = _classify_rank_suit(crop, (sx, sy, sw, sh), slot, tpl_root)
        if rank and suit:
            return {
                "name": slot.name,
                "box": {"x": sx, "y": sy, "w": sw, "h": sh},
                "state": "card",
                "card": f"{rank}{suit}",
                "conf": float(clf_conf),
                "reason": "variance+suit+OCR success",
            }
        elif suit:  # We have suit but no rank - your proven method is very reliable
            # Since your suit detection has 100% accuracy, trust it even if OCR fails
            return {
                "name": slot.name,
                "box": {"x": sx, "y": sy, "w": sw, "h": sh},
                "state": "card",
                "card": f"?{suit}",  # Use ? as placeholder for failed rank OCR
                "conf": float(0.8),  # High confidence in suit, lower due to missing rank
                "reason": "suit detected, OCR failed on rank",
            }
        else:
            # No suit and no rank detected - likely false positive
            return {
                "name": slot.name,
                "box": {"x": sx, "y": sy, "w": sw, "h": sh},
                "state": "empty",
                "card": "",
                "conf": float(kind_conf * 0.5),  # Lower confidence for failed detection
                "reason": "variance high but no valid card detected",
            }
    else:
        # Empty slot (showing table background)
        return {
            "name": slot.name,
            "box": {"x": sx, "y": sy, "w": sw, "h": sh},
            "state": "empty",
            "card": "",
            "conf": float(kind_conf),
            "reason": "variance below threshold",
        }


def _process_hero_slot(slot: Slot, image: Image.Image, theme: ThemeConfig) -> Dict[str, Any]:
    """Process a hero card slot. Hero cards can be face, back, or empty."""
    img = _ensure_rgb(image)
    W, H = img.size
    tpl_root = Path(theme.template_root)
    
    sx, sy, sw, sh = _rel_box(W, H, slot.x, slot.y, slot.w, slot.h)
    crop = img.crop((sx, sy, sx + sw, sy + sh))
    kind, kind_conf = _classify_hero_card_presence(crop, (sx, sy, sw, sh), slot)
    
    if kind == "back" and kind_conf > 0.3:  # Only report back if confident
        return {
            "name": slot.name,
            "box": {"x": sx, "y": sy, "w": sw, "h": sh},
            "state": "card",
            "card": "back",
            "conf": float(kind_conf),
            "reason": "back",
        }
    elif kind == "face" and kind_conf > 0.3:  # Only process face cards if confident about presence
        rank, suit, clf_conf = _classify_rank_suit(crop, (sx, sy, sw, sh), slot, tpl_root)
        if rank and suit:
            return {
                "name": slot.name,
                "box": {"x": sx, "y": sy, "w": sw, "h": sh},
                "state": "card",
                "card": f"{rank}{suit}",
                "conf": float(clf_conf),
                "reason": "variance+suit+OCR success",
            }
        elif suit:  # We have suit but no rank - your proven method is very reliable
            # Since your suit detection has 100% accuracy, trust it even if OCR fails
            return {
                "name": slot.name,
                "box": {"x": sx, "y": sy, "w": sw, "h": sh},
                "state": "card",
                "card": f"?{suit}",  # Use ? as placeholder for failed rank OCR
                "conf": float(0.8),  # High confidence in suit, lower due to missing rank
                "reason": "suit detected, OCR failed on rank",
            }
        else:
            # No suit and no rank detected - likely false positive
            return {
                "name": slot.name,
                "box": {"x": sx, "y": sy, "w": sw, "h": sh},
                "state": "empty",
                "card": "",
                "conf": float(kind_conf * 0.5),
                "reason": "variance high but no valid card detected",
            }
    else:
        # Empty slot or low confidence card detection
        return {
            "name": slot.name,
            "box": {"x": sx, "y": sy, "w": sw, "h": sh},
            "state": "empty",
            "card": "",
            "conf": float(kind_conf),
            "reason": "empty",
        }


def detect_board_cards(image: Image.Image, theme: ThemeConfig) -> Dict[str, Any]:
    """Detect community cards on the board (flop, turn, river).
    Board cards are always face-up when present, or empty (showing table background).

    Returns: { slots: [{name, card, state, conf, box, reason}], diagnostics }
      - state ∈ {empty, card}
      - card: e.g., "Ah" if face and classified; "" if empty or unknown face
      - reason: one of {empty, face_unknown, template}
    """
    results: List[Dict[str, Any]] = []

    for slot in theme.board:
        results.append(_process_board_slot(slot, image, theme))

    diagnostics = {
        "template_root_exists": Path(theme.template_root).exists(),
        "board_slots_count": len(results),
    }

    return {"slots": results, "diagnostics": diagnostics}


def detect_hero_cards(image: Image.Image, theme: ThemeConfig) -> Dict[str, Any]:
    """Detect hero's hole cards.
    Hero cards can be face-up, face-down (back), or empty.

    Returns: { slots: [{name, card, state, conf, box, reason}], diagnostics }
      - state ∈ {empty, card}
      - card: e.g., "Ah" if face and classified; "back" if card back; "" if empty/unknown
      - reason: one of {empty, face_unknown, back, template}
    """
    results: List[Dict[str, Any]] = []

    for slot in theme.hero:
        results.append(_process_hero_slot(slot, image, theme))

    diagnostics = {
        "template_root_exists": Path(theme.template_root).exists(),
        "hero_slots_count": len(results),
    }

    return {"slots": results, "diagnostics": diagnostics}


def detect_cards(image: Image.Image, theme: ThemeConfig) -> Dict[str, Any]:
    """Detect cards for board, hero, and (optionally) opponent slots.

    Returns: { slots: [{name, card, state, conf, box, reason}], diagnostics }
      - state ∈ {empty, card}
      - card: e.g., "Ah" if face and classified; "back" if card back; "" if empty/unknown
      - reason: one of {empty, face, face_unknown, back, template}
    """
    results: List[Dict[str, Any]] = []

    # Process all card slots using appropriate logic
    for slot in theme.board:
        results.append(_process_board_slot(slot, image, theme))
    
    for slot in theme.hero:
        results.append(_process_hero_slot(slot, image, theme))
    
    for slot in theme.opponents:
        results.append(_process_hero_slot(slot, image, theme))

    diagnostics = {
        "template_root_exists": Path(theme.template_root).exists(),
        "slots_count": len(results),
    }

    return {"slots": results, "diagnostics": diagnostics}


def overlay_slots(image: Image.Image, slots_out: Dict[str, Any]) -> Image.Image:
    out = image.convert("RGB") if image.mode != "RGB" else image.copy()
    draw = ImageDraw.Draw(out)
    for s in slots_out.get("slots", []):
        b = s.get("box", {})
        x, y, w, h = b.get("x", 0), b.get("y", 0), b.get("w", 0), b.get("h", 0)
        state = s.get("state")
        reason = s.get("reason")
        if state == "card":
            # Distinguish back via reason for visibility
            color = (240, 180, 0) if reason == "back" else (0, 200, 0)
        else:
            color = (200, 60, 60)
        draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
        label = f"{s.get('name')}:{s.get('card','')}"
        draw.text((x + 4, y + 4), label, fill=color)
    return out


def overlay_slots_with_glyphs(image: Image.Image, slots_out: Dict[str, Any], theme: ThemeConfig) -> Image.Image:
    """Enhanced overlay that shows slot boxes AND rank/suit boxes"""
    out = image.convert("RGB") if image.mode != "RGB" else image.copy()
    draw = ImageDraw.Draw(out)
    W, H = out.size
    
    # Get all slots from theme
    all_slots = theme.board + theme.hero + theme.opponents
    slot_lookup = {slot.name: slot for slot in all_slots}
    
    for s in slots_out.get("slots", []):
        b = s.get("box", {})
        x, y, w, h = b.get("x", 0), b.get("y", 0), b.get("w", 0), b.get("h", 0)
        state = s.get("state")
        slot_name = s.get("name", "")

        # Main slot box color
        reason = s.get("reason")
        if state == "card":
            color = (240, 180, 0) if reason == "back" else (0, 200, 0)
        else:
            color = (200, 60, 60)
        
        # Draw main slot box
        draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
        label = f"{slot_name}:{s.get('card','')}"
        draw.text((x + 4, y + 4), label, fill=color)
        
        # Draw rank and suit boxes if slot config exists
        if slot_name in slot_lookup:
            slot = slot_lookup[slot_name]
            
            # Use the same calculation method as in _classify_rank_suit
            slot_box = (x, y, w, h)
            
            # Rank box (green) - using _subbox calculation
            rbox = _subbox(slot_box, slot.rank_box)
            rx, ry, rw, rh = rbox
            draw.rectangle([rx, ry, rx + rw, ry + rh], outline=(0, 255, 0), width=2)
            draw.text((rx + 2, max(0, ry - 15)), "R", fill=(0, 255, 0))
            
            # Suit box (yellow) - using _subbox calculation  
            sbox = _subbox(slot_box, slot.suit_box)
            sx, sy, sw, sh = sbox
            draw.rectangle([sx, sy, sx + sw, sy + sh], outline=(255, 255, 0), width=2)
            draw.text((sx + 2, max(0, sy - 15)), "S", fill=(255, 255, 0))
    
    return out

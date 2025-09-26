from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float


@dataclass
class CardBox:
    x: float
    y: float
    w: float
    h: float
    rank_box: Box
    suit_box: Box


@dataclass
class PlayerSubBoxes:
    name: Box
    card1: CardBox
    card2: CardBox
    stack: Box
    betting_size: Box


@dataclass
class PlayerBox:
    position: int
    name: str
    main_box: Box
    sub_boxes: PlayerSubBoxes


@dataclass
class PlayerDetectionConfig:
    text_similarity_threshold: float = 0.8
    stack_number_pattern: str = r"\$?[0-9,]+\.?[0-9]*"
    card_detection_enabled: bool = True
    empty_seat_threshold: float = 0.3


@dataclass
class PlayerInfoConfig:
    player_detection: PlayerDetectionConfig
    player_boxes: List[PlayerBox]
    pot_box: Optional[Box] = None


@dataclass
class PlayerInfo:
    position: int
    name: str
    is_empty: bool
    has_cards: bool
    stack_amount: Optional[str]
    betting_amount: Optional[str]
    card1_rank: Optional[str]
    card1_suit: Optional[str]
    card2_rank: Optional[str]
    card2_suit: Optional[str]
    confidence: float


def _default_player_config_path() -> Path:
    """Return the absolute path to the repo's default player config file."""
    return Path(__file__).resolve().parents[2] / "config" / "player_info.json"


def _resolve_player_config_path(config_path: Union[str, Path, None]) -> Path:
    """Resolve a provided config path, falling back to the repo default."""
    default_path = _default_player_config_path()
    if config_path is None:
        return default_path
    p = Path(config_path)
    if p.is_absolute() and p.exists():
        return p
    if p.exists():
        return p
    rr = Path(__file__).resolve().parents[2] / p
    if rr.exists():
        return rr
    return default_path


def load_player_config(config_path: Union[str, Path, None] = None) -> PlayerInfoConfig:
    """Load player info configuration from JSON file."""
    path = _resolve_player_config_path(config_path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Parse detection settings
        detection_data = data.get("player_detection", {})
        player_detection = PlayerDetectionConfig(
            text_similarity_threshold=float(detection_data.get("text_similarity_threshold", 0.8)),
            stack_number_pattern=detection_data.get("stack_number_pattern", r"\$?[0-9,]+\.?[0-9]*"),
            card_detection_enabled=bool(detection_data.get("card_detection_enabled", True)),
            empty_seat_threshold=float(detection_data.get("empty_seat_threshold", 0.3))
        )
        
        # Parse player boxes
        player_boxes = []
        for box_data in data.get("player_boxes", []):
            main_box = Box(**box_data["main_box"])
            
            sub_data = box_data["sub_boxes"]
            
            # Parse card1 and card2
            card1_data = sub_data["card1"]
            card1_box = CardBox(
                x=card1_data["x"],
                y=card1_data["y"],
                w=card1_data["w"],
                h=card1_data["h"],
                rank_box=Box(**card1_data["rank_box"]),
                suit_box=Box(**card1_data["suit_box"])
            )
            
            card2_data = sub_data["card2"]
            card2_box = CardBox(
                x=card2_data["x"],
                y=card2_data["y"],
                w=card2_data["w"],
                h=card2_data["h"],
                rank_box=Box(**card2_data["rank_box"]),
                suit_box=Box(**card2_data["suit_box"])
            )
            
            sub_boxes = PlayerSubBoxes(
                name=Box(**sub_data["name"]),
                card1=card1_box,
                card2=card2_box,
                stack=Box(**sub_data["stack"]),
                betting_size=Box(**sub_data["betting_size"])
            )
            
            player_boxes.append(PlayerBox(
                position=box_data["position"],
                name=box_data["name"],
                main_box=main_box,
                sub_boxes=sub_boxes
            ))
        
        # Parse pot box if present
        pot_box = None
        if "pot_box" in data and data["pot_box"]:
            pot_box = Box(**data["pot_box"])
        
        return PlayerInfoConfig(
            player_detection=player_detection,
            player_boxes=player_boxes,
            pot_box=pot_box
        )
    except FileNotFoundError:
        return PlayerInfoConfig(
            player_detection=PlayerDetectionConfig(),
            player_boxes=[],
            pot_box=None
        )


def _rel_box_to_abs(img_w: int, img_h: int, box: Box) -> Tuple[int, int, int, int]:
    """Convert relative coordinates to absolute pixel coordinates."""
    x = int(round(box.x * img_w))
    y = int(round(box.y * img_h))
    w = max(1, int(round(box.w * img_w)))
    h = max(1, int(round(box.h * img_h)))
    return x, y, w, h


def _extract_text_from_region(image: Image.Image, region_box: Tuple[int, int, int, int]) -> str:
    """Extract text from image region using PaddleOCR."""
    try:
        # Import OCR utils from our working implementation
        from .ocr_utils import extract_text_from_region
        
        result = extract_text_from_region(image, region_box)
        return result.get('text', '')
        
    except ImportError:
        # Fallback if OCR not available
        return ""
    except Exception as e:
        # Log error but don't crash
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(f"OCR extraction failed: {e}")
        return ""


def _detect_empty_seat(image: Image.Image, region_box: Tuple[int, int, int, int], threshold: float) -> bool:
    """Detect if a seat is empty based on image analysis."""
    x, y, w, h = region_box
    region = image.crop((x, y, x + w, y + h))
    
    # Convert to grayscale and analyze brightness/variance
    gray = region.convert("L")
    pixels = np.array(gray)
    
    # Calculate variance - empty seats typically have lower variance
    variance = np.var(pixels) / 255.0
    
    return variance < threshold


def _detect_cards_present(image: Image.Image, cards_box: Tuple[int, int, int, int]) -> bool:
    """Detect if cards are present in the cards region.

    Heuristic: Player hole cards render as either
      - Face-up: bright gray/white background (low S, high V)
      - Backside: dark gold/yellow (gold H band, higher S, moderate/high V)

    Returns True when either gray/white or gold ratios exceed small thresholds.
    """
    x, y, w, h = cards_box
    region = image.crop((x, y, x + w, y + h))

    try:
        # Convert to HSV (0..255) and compute gray/white mask
        hsv = np.array(region.convert("HSV"), dtype=np.uint8)
        H = hsv[..., 0]
        S = hsv[..., 1]
        V = hsv[..., 2]

        # Bright gray/white background (face-up)
        gray_mask = (S <= 60) & (V >= 180)
        gray_ratio = float(gray_mask.mean())

        # Gold backside (dark gold/yellow band)
        gold_h = (H >= 10) & (H <= 45)  # approx yellow/gold in PIL HSV scale
        gold_sv = (S >= 90) & (V >= 90)
        gold_mask = gold_h & gold_sv
        gold_ratio = float(gold_mask.mean())

        return (gray_ratio >= 0.05) or (gold_ratio >= 0.03)
    except Exception:
        # Fallback: use variance as a weak signal
        gray = region.convert("L")
        pixels = np.array(gray)
        variance = np.var(pixels)
        return variance > 500


def _extract_stack_amount(text: str, pattern: str) -> Optional[float]:
    """Extract and parse stack amount from text."""
    try:
        # Import our proven money parser
        from .ocr_utils import parse_money_string
        
        # Use our proven parser instead of basic regex
        amount = parse_money_string(text)
        return amount
        
    except ImportError:
        # Fallback to regex pattern if OCR utils not available
        match = re.search(pattern, text)
        if match:
            try:
                # Basic parsing for fallback
                amount_str = match.group(0).replace('$', '').replace(',', '')
                return float(amount_str)
            except ValueError:
                return None
        return None
    except Exception:
        return None


def _detect_red_text(image: Image.Image, region_box: Tuple[int, int, int, int]) -> Tuple[bool, float]:
    """Detect red-colored text in a region using HSV gates (PIL scale 0..255).

    - Red hue wraps around 0/255; gate both ends of the hue circle.
    - Require moderate-high saturation and value to pick up UI text.

    Returns (has_red, ratio)
    """
    x, y, w, h = region_box
    if w <= 0 or h <= 0:
        return False, 0.0
    region = image.crop((x, y, x + w, y + h))
    hsv = np.array(region.convert("HSV"), dtype=np.uint8)
    H = hsv[..., 0]
    S = hsv[..., 1]
    V = hsv[..., 2]

    h_margin = 15  # ~21 degrees
    red_band = (H <= h_margin) | (H >= (255 - h_margin))
    s_min = 120
    v_min = 80
    sv_gate = (S >= s_min) & (V >= v_min)
    mask = red_band & sv_gate
    ratio = float(mask.mean())
    return (ratio >= 0.02), ratio


def detect_player_info(image: Image.Image, config: Optional[PlayerInfoConfig] = None) -> Dict[str, Any]:
    """Detect player information from all configured positions."""
    if config is None:
        config = load_player_config(None)
    
    img = image.convert("RGB") if image.mode != "RGB" else image
    W, H = img.size
    
    players = []
    
    for player_box in config.player_boxes:
        
        # Convert main box relative coordinates to absolute
        main_x, main_y, main_w, main_h = _rel_box_to_abs(W, H, player_box.main_box)
        
        # Convert sub-box coordinates relative to main box
        name_x = main_x + int(player_box.sub_boxes.name.x * main_w)
        name_y = main_y + int(player_box.sub_boxes.name.y * main_h)
        name_w = int(player_box.sub_boxes.name.w * main_w)
        name_h = int(player_box.sub_boxes.name.h * main_h)
        
        # Card1 coordinates
        card1_x = main_x + int(player_box.sub_boxes.card1.x * main_w)
        card1_y = main_y + int(player_box.sub_boxes.card1.y * main_h)
        card1_w = int(player_box.sub_boxes.card1.w * main_w)
        card1_h = int(player_box.sub_boxes.card1.h * main_h)
        
        card1_rank_x = main_x + int(player_box.sub_boxes.card1.rank_box.x * main_w)
        card1_rank_y = main_y + int(player_box.sub_boxes.card1.rank_box.y * main_h)
        card1_rank_w = int(player_box.sub_boxes.card1.rank_box.w * main_w)
        card1_rank_h = int(player_box.sub_boxes.card1.rank_box.h * main_h)
        
        card1_suit_x = main_x + int(player_box.sub_boxes.card1.suit_box.x * main_w)
        card1_suit_y = main_y + int(player_box.sub_boxes.card1.suit_box.y * main_h)
        card1_suit_w = int(player_box.sub_boxes.card1.suit_box.w * main_w)
        card1_suit_h = int(player_box.sub_boxes.card1.suit_box.h * main_h)
        
        # Card2 coordinates
        card2_x = main_x + int(player_box.sub_boxes.card2.x * main_w)
        card2_y = main_y + int(player_box.sub_boxes.card2.y * main_h)
        card2_w = int(player_box.sub_boxes.card2.w * main_w)
        card2_h = int(player_box.sub_boxes.card2.h * main_h)
        
        card2_rank_x = main_x + int(player_box.sub_boxes.card2.rank_box.x * main_w)
        card2_rank_y = main_y + int(player_box.sub_boxes.card2.rank_box.y * main_h)
        card2_rank_w = int(player_box.sub_boxes.card2.rank_box.w * main_w)
        card2_rank_h = int(player_box.sub_boxes.card2.rank_box.h * main_h)
        
        card2_suit_x = main_x + int(player_box.sub_boxes.card2.suit_box.x * main_w)
        card2_suit_y = main_y + int(player_box.sub_boxes.card2.suit_box.y * main_h)
        card2_suit_w = int(player_box.sub_boxes.card2.suit_box.w * main_w)
        card2_suit_h = int(player_box.sub_boxes.card2.suit_box.h * main_h)
        
        stack_x = main_x + int(player_box.sub_boxes.stack.x * main_w)
        stack_y = main_y + int(player_box.sub_boxes.stack.y * main_h)
        stack_w = int(player_box.sub_boxes.stack.w * main_w)
        stack_h = int(player_box.sub_boxes.stack.h * main_h)
        
        bet_x = main_x + int(player_box.sub_boxes.betting_size.x * main_w)
        bet_y = main_y + int(player_box.sub_boxes.betting_size.y * main_h)
        bet_w = int(player_box.sub_boxes.betting_size.w * main_w)
        bet_h = int(player_box.sub_boxes.betting_size.h * main_h)
        
        # Detect if seat is empty
        is_empty = _detect_empty_seat(
            img, 
            (main_x, main_y, main_w, main_h), 
            config.player_detection.empty_seat_threshold
        )
        
        # Initialize default values
        player_name = ""
        stack_amount = None
        betting_amount = None
        card1_rank = None
        card1_suit = None
        card2_rank = None
        card2_suit = None
        has_cards = False
        confidence = 0.5
        is_all_in = False
        
        if not is_empty:
            # Extract text from regions
            # Extract player name with preprocessing optimized for dark background
            try:
                from .ocr_utils import extract_player_name as _extract_name
                name_text = _extract_name(img, (name_x, name_y, name_w, name_h))
            except Exception:
                name_text = _extract_text_from_region(img, (name_x, name_y, name_w, name_h))
            stack_text = _extract_text_from_region(img, (stack_x, stack_y, stack_w, stack_h))
            bet_text = _extract_text_from_region(img, (bet_x, bet_y, bet_w, bet_h))
            
            # Extract information
            player_name = name_text.strip()
            stack_amount = _extract_stack_amount(stack_text, config.player_detection.stack_number_pattern)
            betting_amount = _extract_stack_amount(bet_text, config.player_detection.stack_number_pattern)

            # Red stack text indicates ALL-IN with 0 BB left
            try:
                has_red, _ = _detect_red_text(img, (stack_x, stack_y, stack_w, stack_h))
                if has_red:
                    is_all_in = True
                    stack_amount = 0.0
            except Exception:
                pass
            
            # Detect cards if enabled
            if config.player_detection.card_detection_enabled:
                card1_present = _detect_cards_present(img, (card1_x, card1_y, card1_w, card1_h))
                card2_present = _detect_cards_present(img, (card2_x, card2_y, card2_w, card2_h))
                has_cards = card1_present or card2_present
                
                if card1_present:
                    card1_rank_text = _extract_text_from_region(img, (card1_rank_x, card1_rank_y, card1_rank_w, card1_rank_h))
                    card1_suit_text = _extract_text_from_region(img, (card1_suit_x, card1_suit_y, card1_suit_w, card1_suit_h))
                    card1_rank = card1_rank_text.strip() if card1_rank_text.strip() else None
                    card1_suit = card1_suit_text.strip() if card1_suit_text.strip() else None
                
                if card2_present:
                    card2_rank_text = _extract_text_from_region(img, (card2_rank_x, card2_rank_y, card2_rank_w, card2_rank_h))
                    card2_suit_text = _extract_text_from_region(img, (card2_suit_x, card2_suit_y, card2_suit_w, card2_suit_h))
                    card2_rank = card2_rank_text.strip() if card2_rank_text.strip() else None
                    card2_suit = card2_suit_text.strip() if card2_suit_text.strip() else None
            
            # Calculate confidence based on detected information
            confidence = 0.8 if player_name else 0.3

            # Business logic: if player has cards and ALL-IN -> keep; else treat as left seat
            if has_cards:
                if is_all_in:
                    # Keep has_cards True and seat not empty
                    is_empty = False
                else:
                    # Treat as player left the seat (cards without ALL-IN)
                    is_empty = True
                    has_cards = False
        
        player_info = PlayerInfo(
            position=player_box.position,
            name=player_name,
            is_empty=is_empty,
            has_cards=has_cards,
            stack_amount=stack_amount,
            betting_amount=betting_amount,
            card1_rank=card1_rank,
            card1_suit=card1_suit,
            card2_rank=card2_rank,
            card2_suit=card2_suit,
            confidence=confidence
        )
        
        players.append({
            "position": player_info.position,
            "name": player_info.name,
            "is_empty": player_info.is_empty,
            "has_cards": player_info.has_cards,
            "stack_amount": player_info.stack_amount,
            "betting_amount": player_info.betting_amount,
            "is_all_in": is_all_in,
            "card1_rank": player_info.card1_rank,
            "card1_suit": player_info.card1_suit,
            "card2_rank": player_info.card2_rank,
            "card2_suit": player_info.card2_suit,
            "confidence": player_info.confidence,
            "boxes": {
                "main": {"x": main_x, "y": main_y, "w": main_w, "h": main_h},
                "name": {"x": name_x, "y": name_y, "w": name_w, "h": name_h},
                "card1": {"x": card1_x, "y": card1_y, "w": card1_w, "h": card1_h},
                "card1_rank": {"x": card1_rank_x, "y": card1_rank_y, "w": card1_rank_w, "h": card1_rank_h},
                "card1_suit": {"x": card1_suit_x, "y": card1_suit_y, "w": card1_suit_w, "h": card1_suit_h},
                "card2": {"x": card2_x, "y": card2_y, "w": card2_w, "h": card2_h},
                "card2_rank": {"x": card2_rank_x, "y": card2_rank_y, "w": card2_rank_w, "h": card2_rank_h},
                "card2_suit": {"x": card2_suit_x, "y": card2_suit_y, "w": card2_suit_w, "h": card2_suit_h},
                "stack": {"x": stack_x, "y": stack_y, "w": stack_w, "h": stack_h},
                "betting": {"x": bet_x, "y": bet_y, "w": bet_w, "h": bet_h}
            }
        })
    
    # Detect pot if configured
    pot_amount = None
    pot_box_abs = None
    if config.pot_box:
        pot_x, pot_y, pot_w, pot_h = _rel_box_to_abs(W, H, config.pot_box)
        pot_box_abs = {"x": pot_x, "y": pot_y, "w": pot_w, "h": pot_h}
        pot_text = _extract_text_from_region(img, (pot_x, pot_y, pot_w, pot_h))
        pot_amount = _extract_stack_amount(pot_text, config.player_detection.stack_number_pattern)
    
    return {
        "players": players,
        "total_players": len([p for p in players if not p["is_empty"]]),
        "empty_seats": len([p for p in players if p["is_empty"]]),
        "players_with_cards": len([p for p in players if p["has_cards"]]),
        "pot_amount": pot_amount,
        "pot_box": pot_box_abs,
        "diagnostics": {
            "positions_checked": len(players),
            "config_loaded": True,
            "pot_detected": pot_amount is not None
        }
    }


def overlay_player_detection(image: Image.Image, detection_result: Dict[str, Any]) -> Image.Image:
    """Draw overlay showing player detection boxes and information."""
    out = image.convert("RGB") if image.mode != "RGB" else image.copy()
    draw = ImageDraw.Draw(out)
    
    for player in detection_result.get("players", []):
        boxes = player.get("boxes", {})
        is_empty = player.get("is_empty", True)
        has_cards = player.get("has_cards", False)
        position = player.get("position", 0)
        name = player.get("name", "")
        
        
        # Color coding
        if is_empty:
            main_color = (128, 128, 128)  # Gray for empty seats
        elif has_cards:
            main_color = (0, 255, 0)  # Green for players with cards
        else:
            main_color = (255, 255, 0)  # Yellow for players without cards
        
        # Draw main box
        main_box = boxes.get("main", {})
        if main_box:
            x, y, w, h = main_box["x"], main_box["y"], main_box["w"], main_box["h"]
            draw.rectangle([x, y, x + w, y + h], outline=main_color, width=2)
            
            # Label
            label = f"P{position}: {name}" if name else f"P{position}: {'Empty' if is_empty else 'Unknown'}"
            draw.text((x + 2, y + 2), label, fill=main_color)
        
        # Draw sub-boxes with different colors
        sub_colors = {
            "name": (255, 0, 0),      # Red
            "stack": (255, 165, 0),   # Orange
            "betting": (128, 0, 128)  # Purple
        }
        
        for box_type, color in sub_colors.items():
            box = boxes.get(box_type, {})
            if box:
                x, y, w, h = box["x"], box["y"], box["w"], box["h"]
                draw.rectangle([x, y, x + w, y + h], outline=color, width=1)
        
        # Draw card1 boxes
        card1_box = boxes.get("card1", {})
        if card1_box:
            x, y, w, h = card1_box["x"], card1_box["y"], card1_box["w"], card1_box["h"]
            draw.rectangle([x, y, x + w, y + h], outline=(0, 0, 255), width=1)  # Blue
        
        card1_rank_box = boxes.get("card1_rank", {})
        if card1_rank_box:
            x, y, w, h = card1_rank_box["x"], card1_rank_box["y"], card1_rank_box["w"], card1_rank_box["h"]
            draw.rectangle([x, y, x + w, y + h], outline=(0, 255, 255), width=1)  # Cyan
        
        card1_suit_box = boxes.get("card1_suit", {})
        if card1_suit_box:
            x, y, w, h = card1_suit_box["x"], card1_suit_box["y"], card1_suit_box["w"], card1_suit_box["h"]
            draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 255), width=1)  # Magenta
        
        # Draw card2 boxes
        card2_box = boxes.get("card2", {})
        if card2_box:
            x, y, w, h = card2_box["x"], card2_box["y"], card2_box["w"], card2_box["h"]
            draw.rectangle([x, y, x + w, y + h], outline=(0, 150, 255), width=1)  # Light Blue
        
        card2_rank_box = boxes.get("card2_rank", {})
        if card2_rank_box:
            x, y, w, h = card2_rank_box["x"], card2_rank_box["y"], card2_rank_box["w"], card2_rank_box["h"]
            draw.rectangle([x, y, x + w, y + h], outline=(150, 255, 255), width=1)  # Light Cyan
        
        card2_suit_box = boxes.get("card2_suit", {})
        if card2_suit_box:
            x, y, w, h = card2_suit_box["x"], card2_suit_box["y"], card2_suit_box["w"], card2_suit_box["h"]
            draw.rectangle([x, y, x + w, y + h], outline=(255, 150, 255), width=1)  # Light Magenta
    
    # Draw pot box
    pot_box = detection_result.get("pot_box", {})
    if pot_box:
        x, y, w, h = pot_box["x"], pot_box["y"], pot_box["w"], pot_box["h"]
        draw.rectangle([x, y, x + w, y + h], outline=(255, 255, 0), width=3)  # Yellow, thicker line
        
        # Pot label
        pot_amount = detection_result.get("pot_amount", "")
        label = f"POT: {pot_amount}" if pot_amount else "POT"
        draw.text((x + 2, y + 2), label, fill=(255, 255, 0))
    
    return out

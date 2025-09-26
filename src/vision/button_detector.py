from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class ButtonDetectionConfig:
    yellow_h_min: int = 20
    yellow_h_max: int = 30
    yellow_s_min: int = 100
    yellow_v_min: int = 150
    min_area: int = 50
    max_area: int = 2000
    # Optional fractional area thresholds (relative to region area)
    min_area_frac: Optional[float] = None
    max_area_frac: Optional[float] = None
    circularity_threshold: float = 0.6


@dataclass
class PlayerPosition:
    name: str
    x: float
    y: float
    w: float
    h: float


@dataclass
class ButtonConfig:
    button_detection: ButtonDetectionConfig
    player_positions: List[PlayerPosition]


def _default_button_config_path() -> Path:
    """Return the absolute path to the repo's default button config file."""
    # .../src/vision/button_detector.py -> repo root is parents[2]
    return Path(__file__).resolve().parents[2] / "config" / "button_detector.json"


def _resolve_button_config_path(config_path: str | Path | None) -> Path:
    """Resolve a provided config path, falling back to the repo default.

    - Accepts absolute or relative paths.
    - If relative and not found from CWD, tries repo root.
    - If None or not found, falls back to repo default.
    """
    default_path = _default_button_config_path()
    if config_path is None:
        return default_path
    p = Path(config_path)
    if p.is_absolute() and p.exists():
        return p
    # Try CWD relative
    if p.exists():
        return p
    # Try repo-root relative
    rr = Path(__file__).resolve().parents[2] / p
    if rr.exists():
        return rr
    return default_path


def load_button_config(config_path: str | Path | None = None) -> ButtonConfig:
    """Load button detection configuration.

    If `config_path` is None, loads from the repo default at
    `<repo>/config/button_detector.json`.
    """
    path = _resolve_button_config_path(config_path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Parse button detection settings
        btn_data = data.get("button_detection", {})
        button_detection = ButtonDetectionConfig(
            yellow_h_min=int(btn_data.get("yellow_h_min", 20)),
            yellow_h_max=int(btn_data.get("yellow_h_max", 30)),
            yellow_s_min=int(btn_data.get("yellow_s_min", 100)),
            yellow_v_min=int(btn_data.get("yellow_v_min", 150)),
            min_area=int(btn_data.get("min_area", 50)),
            max_area=int(btn_data.get("max_area", 2000)),
            min_area_frac=(float(btn_data["min_area_frac"]) if "min_area_frac" in btn_data and btn_data["min_area_frac"] is not None else None),
            max_area_frac=(float(btn_data["max_area_frac"]) if "max_area_frac" in btn_data and btn_data["max_area_frac"] is not None else None),
            circularity_threshold=float(btn_data.get("circularity_threshold", 0.6))
        )
        
        # Parse player positions
        positions = []
        for pos_data in data.get("player_positions", []):
            positions.append(PlayerPosition(
                name=pos_data["name"],
                x=float(pos_data["x"]),
                y=float(pos_data["y"]),
                w=float(pos_data["w"]),
                h=float(pos_data["h"])
            ))
        
        return ButtonConfig(
            button_detection=button_detection,
            player_positions=positions
        )
    except FileNotFoundError:
        # Provide safe defaults when file is missing
        return ButtonConfig(
            button_detection=ButtonDetectionConfig(),
            player_positions=[]
        )


def _pil_to_hsv_np(img: Image.Image) -> np.ndarray:
    """Convert PIL image to HSV numpy array using OpenCV's HSV scale.

    OpenCV encodes Hue in [0, 179] (S, V in [0, 255]). This aligns with the
    typical HSV thresholds provided in the config. Using PIL's HSV conversion
    yields Hue in [0, 255], which mismatches those thresholds and can cause
    missed detections.
    """
    try:
        import cv2
    except ImportError:
        # Fallback to PIL conversion if OpenCV is unavailable, but rescale Hue
        # from [0,255] to OpenCV's [0,179] so that thresholds remain consistent.
        rgb_img = img.convert("RGB") if img.mode != "RGB" else img
        hsv_pil = np.array(rgb_img.convert("HSV"), dtype=np.uint8)
        hsv = hsv_pil.copy()
        hsv[..., 0] = (hsv_pil[..., 0].astype(np.uint16) * 179 // 255).astype(np.uint8)
        return hsv

    rgb_img = img.convert("RGB") if img.mode != "RGB" else img
    rgb_np = np.array(rgb_img, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)
    return hsv


def _rel_box(img_w: int, img_h: int, x: float, y: float, w: float, h: float) -> Tuple[int, int, int, int]:
    """Convert relative coordinates to absolute pixel coordinates"""
    rx = int(round(x * img_w))
    ry = int(round(y * img_h))
    rw = max(1, int(round(w * img_w)))
    rh = max(1, int(round(h * img_h)))
    return rx, ry, rw, rh


def detect_yellow_button_in_region(image: Image.Image, region_box: Tuple[int, int, int, int], config: ButtonDetectionConfig) -> Optional[Tuple[int, int]]:
    """Detect yellow button (coin) in a specific region. Returns center coordinates if found."""
    try:
        import cv2  # type: ignore
        has_cv2 = True
    except Exception:
        has_cv2 = False
    
    x, y, w, h = region_box
    
    # Crop to region
    region = image.crop((x, y, x + w, y + h))
    hsv = _pil_to_hsv_np(region)
    
    # Create mask for yellow color
    lower_yellow = np.array([config.yellow_h_min, config.yellow_s_min, config.yellow_v_min])
    upper_yellow = np.array([config.yellow_h_max, 255, 255])

    # Effective area thresholds (support window scaling via fractional config)
    region_area = max(1, w * h)
    eff_min_area = int(config.min_area)
    eff_max_area = int(config.max_area)
    if config.min_area_frac is not None:
        try:
            eff_min_area = max(1, int(region_area * float(config.min_area_frac)))
        except Exception:
            pass
    if config.max_area_frac is not None:
        try:
            eff_max_area = max(eff_min_area + 1, int(region_area * float(config.max_area_frac)))
        except Exception:
            pass

    if has_cv2:
        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        # Light cleanup to reduce speckles and fill small gaps
        if np.any(mask):
            mask = cv2.medianBlur(mask, 3)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area (scale-aware)
            if eff_min_area <= area <= eff_max_area:
                # Check circularity (buttons should be roughly circular)
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    
                    if circularity >= config.circularity_threshold:
                        # Get center of contour
                        M = cv2.moments(contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            # Convert back to image coordinates
                            return (x + cx, y + cy)
    else:
        # Numpy fallback: build mask and compute centroid + isotropy as roundness proxy
        H = hsv[..., 0]
        S = hsv[..., 1]
        V = hsv[..., 2]
        mask = (
            (H >= lower_yellow[0]) & (H <= upper_yellow[0]) &
            (S >= lower_yellow[1]) &
            (V >= lower_yellow[2])
        )
        ys, xs = np.where(mask)
        area = int(xs.size)
        if eff_min_area <= area <= eff_max_area and area > 0:
            cx = int(xs.mean())
            cy = int(ys.mean())
            # Roundness via covariance eigenvalue ratio (1.0 is perfectly round)
            if xs.size >= 3:
                coords = np.column_stack((xs, ys)).astype(np.float32)
                cov = np.cov(coords, rowvar=False)
                w, _ = np.linalg.eig(cov)
                w = np.sort(np.real(w))
                if w[-1] > 0:
                    ratio = float(w[0] / w[1])
                    if ratio >= max(0.4, config.circularity_threshold * 0.8):
                        return (x + cx, y + cy)
    
    return None


def detect_button_position(image: Image.Image, config: Optional[ButtonConfig] = None) -> Dict[str, Any]:
    """Detect which player position has the button.

    If `config` is None, the default repo config is loaded automatically.
    """
    if config is None:
        config = load_button_config(None)
    img = image.convert("RGB") if image.mode != "RGB" else image
    W, H = img.size
    
    results = []
    button_found = None
    
    for position in config.player_positions:
        # Convert relative position to absolute coordinates
        px, py, pw, ph = _rel_box(W, H, position.x, position.y, position.w, position.h)
        region_box = (px, py, pw, ph)
        
        # Check for button in this region
        button_center = detect_yellow_button_in_region(img, region_box, config.button_detection)
        
        has_button = button_center is not None
        if has_button:
            button_found = position.name
        
        results.append({
            "name": position.name,
            "box": {"x": px, "y": py, "w": pw, "h": ph},
            "has_button": has_button,
            "button_center": button_center
        })
    
    return {
        "positions": results,
        "button_player": button_found,
        "diagnostics": {
            "positions_checked": len(results),
            "button_detected": button_found is not None
        }
    }


def overlay_button_detection(image: Image.Image, detection_result: Dict[str, Any]) -> Image.Image:
    """Draw overlay showing player positions and button location"""
    out = image.convert("RGB") if image.mode != "RGB" else image.copy()
    draw = ImageDraw.Draw(out)
    
    for pos in detection_result.get("positions", []):
        box = pos.get("box", {})
        x, y, w, h = box.get("x", 0), box.get("y", 0), box.get("w", 0), box.get("h", 0)
        has_button = pos.get("has_button", False)
        name = pos.get("name", "")
        
        # Color coding
        if has_button:
            color = (0, 255, 0)  # Green for button position
            width = 1
        else:
            color = (255, 0, 0)  # Red for positions without button
            width = 1
        
        # Draw position box
        draw.rectangle([x, y, x + w, y + h], outline=color, width=width)
        
        # Label
        label = f"{name}" + (" [BTN]" if has_button else "")
        draw.text((x + 4, y + 4), label, fill=color)

    return out

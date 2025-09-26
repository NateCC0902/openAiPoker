from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class ROIConfig:
    width_ratio: float = 0.38
    height_ratio: float = 0.16
    anchor: str = "bottom_right"  # only bottom_right supported for now


@dataclass
class TypingBetAmountConfig:
    x_ratio: float = 0.4
    y_ratio: float = 0.3
    width_ratio: float = 0.15
    height_ratio: float = 0.08


@dataclass
class FoldButtonConfig:
    x_ratio: float = 0.2
    y_ratio: float = 0.8
    width_ratio: float = 0.1
    height_ratio: float = 0.06


@dataclass
class CheckButtonConfig:
    x_ratio: float = 0.4
    y_ratio: float = 0.8
    width_ratio: float = 0.1
    height_ratio: float = 0.06


@dataclass
class RaiseButtonConfig:
    x_ratio: float = 0.6
    y_ratio: float = 0.8
    width_ratio: float = 0.1
    height_ratio: float = 0.06


@dataclass
class HSVGate:
    h: Tuple[int, int] = (0, 255)   # 0..255 for PIL HSV (not OpenCV)
    s: Tuple[int, int] = (120, 255)
    v: Tuple[int, int] = (140, 255)


@dataclass
class TemplateConfig:
    enabled: bool = True
    directory: str = "assets/templates"
    threshold: float = 0.75
    scales: Tuple[float, ...] = (0.85, 1.0, 1.15)


@dataclass
class SmoothingConfig:
    window_size: int = 3
    positives_to_true: int = 2
    negatives_to_false: int = 2


@dataclass
class TurnDetectorConfig:
    roi: ROIConfig = None
    typing_bet_amount: TypingBetAmountConfig = None
    fold_button: FoldButtonConfig = None
    check_button: CheckButtonConfig = None
    raise_button: RaiseButtonConfig = None
    hsv_active: HSVGate = None
    active_ratio_threshold: float = 0.05
    template: TemplateConfig = None
    smoothing: SmoothingConfig = None
    
    def __post_init__(self):
        if self.roi is None:
            self.roi = ROIConfig()
        if self.typing_bet_amount is None:
            self.typing_bet_amount = TypingBetAmountConfig()
        if self.fold_button is None:
            self.fold_button = FoldButtonConfig()
        if self.check_button is None:
            self.check_button = CheckButtonConfig()
        if self.raise_button is None:
            self.raise_button = RaiseButtonConfig()
        if self.hsv_active is None:
            self.hsv_active = HSVGate()
        if self.template is None:
            self.template = TemplateConfig()
        if self.smoothing is None:
            self.smoothing = SmoothingConfig()

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "TurnDetectorConfig":
        roi = ROIConfig(**d.get("roi", {}))
        typing_bet_amount = TypingBetAmountConfig(**d.get("typing_bet_amount", {}))
        fold_button = FoldButtonConfig(**d.get("fold_button", {}))
        check_button = CheckButtonConfig(**d.get("check_button", {}))
        raise_button = RaiseButtonConfig(**d.get("raise_button", {}))
        hsv_active = HSVGate(**d.get("hsv_active", {}))
        template = TemplateConfig(**d.get("template", {}))
        smoothing = SmoothingConfig(**d.get("smoothing", {}))
        return TurnDetectorConfig(
            roi=roi,
            typing_bet_amount=typing_bet_amount,
            fold_button=fold_button,
            check_button=check_button,
            raise_button=raise_button,
            hsv_active=hsv_active,
            active_ratio_threshold=float(d.get("active_ratio_threshold", 0.05)),
            template=template,
            smoothing=smoothing,
        )


def load_config(path: str | Path = "config/turn_detector.json") -> TurnDetectorConfig:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return TurnDetectorConfig.from_dict(data)
    except FileNotFoundError:
        return TurnDetectorConfig()
    except Exception:
        # Fall back to defaults on malformed config
        return TurnDetectorConfig()


def _compute_roi_box(img_w: int, img_h: int, cfg) -> Tuple[int, int, int, int]:
    w = max(1, int(img_w * cfg.width_ratio))
    h = max(1, int(img_h * cfg.height_ratio))
    
    # Handle different config types
    if hasattr(cfg, 'anchor'):
        if cfg.anchor == "bottom_right":
            x = img_w - w
            y = img_h - h
        else:
            # default to bottom_right
            x = img_w - w
            y = img_h - h
    else:
        # For TypingBetAmountConfig, use x_ratio and y_ratio
        x = int(img_w * cfg.x_ratio)
        y = int(img_h * cfg.y_ratio)
    
    return x, y, w, h


def _pil_to_hsv_np(img: Image.Image) -> np.ndarray:
    if img.mode != "RGB":
        img = img.convert("RGB")
    hsv = img.convert("HSV")
    return np.array(hsv, dtype=np.uint8)


def _active_mask(hsv_np: np.ndarray, gate: HSVGate) -> np.ndarray:
    h, s, v = hsv_np[..., 0], hsv_np[..., 1], hsv_np[..., 2]
    h_ok = (h >= gate.h[0]) & (h <= gate.h[1])
    s_ok = (s >= gate.s[0]) & (s <= gate.s[1])
    v_ok = (v >= gate.v[0]) & (v <= gate.v[1])
    mask = h_ok & s_ok & v_ok
    return mask.astype(np.uint8)


def _maybe_morph(mask: np.ndarray) -> np.ndarray:
    # Use cv2 morphology if available; otherwise return mask
    try:
        import cv2  # type: ignore

        kernel = np.ones((3, 3), np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        return closed
    except Exception:
        return mask


def _template_match_best_score(roi_rgb: np.ndarray, cfg: TemplateConfig) -> float:
    # Returns best NCC score in [0,1], or 0.0 if unavailable
    try:
        import cv2  # type: ignore
    except Exception:
        return 0.0

    # Convert ROI to grayscale float32
    roi_gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    roi_gray = cv2.normalize(roi_gray, None, 0, 255, cv2.NORM_MINMAX)

    best = 0.0
    template_dir = Path(cfg.directory)
    if not template_dir.exists():
        return 0.0

    template_paths = list(template_dir.glob("*.png")) + list(template_dir.glob("*.jpg"))
    if not template_paths:
        return 0.0

    for tpath in template_paths:
        try:
            tpl = Image.open(tpath).convert("L")
            tpl_np = np.array(tpl, dtype=np.uint8)
        except Exception:
            continue

        for scale in cfg.scales:
            try:
                import cv2  # ensure in this scope
                new_w = max(5, int(tpl_np.shape[1] * scale))
                new_h = max(5, int(tpl_np.shape[0] * scale))
                tpl_rs = cv2.resize(tpl_np, (new_w, new_h), interpolation=cv2.INTER_AREA)

                if new_h > roi_gray.shape[0] or new_w > roi_gray.shape[1]:
                    continue

                res = cv2.matchTemplate(roi_gray, tpl_rs, cv2.TM_CCOEFF_NORMED)
                min_val, max_val, _, _ = cv2.minMaxLoc(res)
                if max_val > best:
                    best = float(max_val)
            except Exception:
                continue

    return best


def detect_turn(image: Image.Image, config: Optional[TurnDetectorConfig] = None) -> Dict[str, Any]:
    """Detect whether it is the hero's turn using deterministic CV.

    Returns dict with keys:
      - is_my_turn: bool
      - confidence: float (0..1)
      - reason: "color" | "template" | "none"
      - roi_box: {x, y, w, h}
      - active_ratio: float (debug)
    """
    cfg = config or load_config()

    if image.mode != "RGB":
        image = image.convert("RGB")
    w, h = image.size
    x, y, rw, rh = _compute_roi_box(w, h, cfg.roi)

    roi = image.crop((x, y, x + rw, y + rh))

    # Color gating
    hsv_np = _pil_to_hsv_np(roi)
    mask = _active_mask(hsv_np, cfg.hsv_active)
    mask = _maybe_morph(mask)
    active_ratio = float(mask.mean())  # since mask is 0/1

    if active_ratio > cfg.active_ratio_threshold:
        confidence = min(1.0, max(0.0, (active_ratio - cfg.active_ratio_threshold) / (1.0 - cfg.active_ratio_threshold)))
        return {
            "is_my_turn": True,
            "confidence": confidence,
            "reason": "color",
            "roi_box": {"x": x, "y": y, "w": rw, "h": rh},
            "active_ratio": active_ratio,
        }

    # Template fallback
    confidence = 0.0
    reason = "none"
    if cfg.template.enabled:
        roi_np = np.array(roi, dtype=np.uint8)
        best = _template_match_best_score(roi_np, cfg.template)
        if best >= cfg.template.threshold:
            confidence = best
            reason = "template"
            return {
                "is_my_turn": True,
                "confidence": confidence,
                "reason": reason,
                "roi_box": {"x": x, "y": y, "w": rw, "h": rh},
                "active_ratio": active_ratio,
            }

    return {
        "is_my_turn": False,
        "confidence": 1.0 - min(1.0, active_ratio / max(1e-6, cfg.active_ratio_threshold)),
        "reason": "none",
        "roi_box": {"x": x, "y": y, "w": rw, "h": rh},
        "active_ratio": active_ratio,
    }


class TemporalTurnSmoother:
    """Temporal smoothing over a sliding window.

    Use like:
        smoother = TemporalTurnSmoother()
        out = smoother.push(detect_turn(image))
    """

    def __init__(self, config: Optional[TurnDetectorConfig] = None):
        self.cfg = config or load_config()
        self.window: List[bool] = []
        self.state: Optional[bool] = None

    def push(self, detection: Dict[str, Any]) -> Dict[str, Any]:
        is_true = bool(detection.get("is_my_turn", False))
        self.window.append(is_true)
        if len(self.window) > self.cfg.smoothing.window_size:
            self.window.pop(0)

        positives = sum(1 for v in self.window if v)
        negatives = len(self.window) - positives

        changed = False
        if self.state is None:
            # initialize to majority
            self.state = positives >= negatives
            changed = True
        else:
            if not self.state and positives >= self.cfg.smoothing.positives_to_true:
                self.state = True
                changed = True
            elif self.state and negatives >= self.cfg.smoothing.negatives_to_false:
                self.state = False
                changed = True

        out = dict(detection)
        out["smoothed_is_my_turn"] = self.state
        out["smoothed_changed"] = changed
        out["window"] = list(self.window)
        return out


def overlay_roi(image: Image.Image, detection: Dict[str, Any]) -> Image.Image:
    """Return a copy of image with ROI rectangle overlayed (green/red)."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    box = detection.get("roi_box", {})
    x, y, w, h = box.get("x", 0), box.get("y", 0), box.get("w", 0), box.get("h", 0)
    color = (0, 200, 0) if detection.get("is_my_turn") else (220, 30, 30)
    draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
    return image


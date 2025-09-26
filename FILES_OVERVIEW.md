# Python Files Overview (Vision)

This document describes the core Python files under `src/vision`. For each file, a concise three‑sentence purpose is followed by its input and output formats.

## src/vision/__init__.py
Purpose: Initializes the `vision` package with a minimal surface and avoids importing optional heavy dependencies at package import time. Encourages importing submodules directly (e.g., `from vision.button_detector import ...`). Exposes no public API beyond package initialization.

Inputs:
- N/A (module import only).

Outputs:
- N/A (module import only).

## src/vision/screenshot.py
Purpose: Provides screen capture utilities via `mss` for full-screen, region, and poker-table window captures. Includes macOS/Linux helpers to find window geometry (AppleScript/wmctrl) and capture multiple GGpoker tables with margin adjustments. Offers convenience methods to save screenshots and returns captured images as PIL Images.

Inputs:
- `ScreenCapture(monitor_index:int=1)`; `capture_full_screen()`, `capture_region(x,y,w,h)`, `set_poker_window_region(...)`, `set_poker_window_by_name(window_name:str)`, and discovery helpers.
- Platform dependencies: macOS AppleScript or Linux `wmctrl` for window discovery; Windows discovery is stubbed.

Outputs:
- PIL `Image.Image` objects (captures); saved file path strings from `save_screenshot`.
- Lists of window dictionaries and list of captured table dicts (`{image, table_id, title, coordinates, size}`) for multi-table capture.

## src/vision/button_detector.py
Purpose: Detects the dealer button (yellow coin) by scanning configured player-position regions using HSV color gates and circularity/area checks. Loads a JSON config describing relative player boxes and yellow thresholds; uses OpenCV when available with a NumPy fallback for masking/centroid. Can render overlays showing all positions and the detected button location.

Inputs:
- `load_button_config(config_path: str|Path|None)` reads config (defaults to `<repo>/config/button_detector.json`).
- `detect_button_position(image: PIL.Image, config: ButtonConfig|None)`; image expected RGB; player boxes are relative [0..1].

Outputs:
- Dict: `{positions:[{name, box{x,y,w,h}, has_button, button_center}], button_player:str|None, diagnostics{...}}`.
- `overlay_button_detection(image, detection_result)` returns a PIL Image with drawn boxes/labels.

## src/vision/card_detector.py
Purpose: Detects card state (empty/face/back) for configured board/hero/opponent slots and classifies rank/suit using template matching if templates are present. Loads a theme config with relative slot boxes and per-slot glyph sub-boxes, plus HSV thresholds for simple presence gating. Includes overlay helpers for slot visualization and optional rank/suit sub-boxes.

Inputs:
- `load_theme(config_path: str|Path='config/card_detector.json')` for `ThemeConfig` (slots, thresholds, `template_root`).
- `detect_cards(image: PIL.Image, theme: ThemeConfig)`; image RGB expected; coordinates are relative [0..1]; templates under `template_root/ranks|suits`.

Outputs:
- Dict: `{slots:[{name, box{x,y,w,h}, state, card, conf, reason}], diagnostics{...}}` where `state ∈ {empty, face, back}` and `card` is like `Ah`/`back`/``.
- `overlay_slots(...)` and `overlay_slots_with_glyphs(...)` return PIL Images with annotations.

## src/vision/turn_detector.py
Purpose: Determines if it’s the hero’s turn using an HSV color-gated ROI (bottom-right by default) and optional template matching as a fallback. Loads a JSON config describing ROI/button boxes, HSV gates, thresholds, and temporal smoothing parameters. Provides a `TemporalTurnSmoother` to stabilize frame-to-frame decisions.

Inputs:
- `load_config(path: str|Path='config/turn_detector.json')` for `TurnDetectorConfig`.
- `detect_turn(image: PIL.Image, config: TurnDetectorConfig|None)`; image RGB expected; optional OpenCV for morphology/template matching.

Outputs:
- Dict: `{is_my_turn:bool, confidence:float, reason:'color'|'template'|'none', roi_box{x,y,w,h}, active_ratio:float}`.
- `TemporalTurnSmoother.push(detection)` augments with `smoothed_is_my_turn`, `smoothed_changed`, `window`; `overlay_roi(...)` returns a PIL Image.

## src/vision/player_info.py
Purpose: Extracts per-player info (presence, name, stack/bet amounts, card presence) using configured boxes around the table; hero position is skipped. Uses heuristics for empty-seat and card presence; OCR calls are placeholders (return empty) to avoid external dependencies. Draws detailed overlays for main/sub-boxes and the pot if configured.

Inputs:
- `load_player_config(config_path: str|Path|None)` for `PlayerInfoConfig` (player boxes, detection settings, optional pot box).
- `detect_player_info(image: PIL.Image, config: PlayerInfoConfig|None)`; image RGB expected; coordinates are relative [0..1].

Outputs:
- Dict: `{players:[{position,name,is_empty,has_cards,stack_amount,betting_amount,card1_rank,card1_suit,card2_rank,card2_suit,confidence,boxes{...}}], total_players, empty_seats, players_with_cards, pot_amount, pot_box, diagnostics{...}}`.
- `overlay_player_detection(image, detection_result)` returns a PIL Image with annotations.



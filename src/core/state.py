from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Literal

from PIL import Image

# Import detector configs from vision package (sibling module)
# Use TYPE_CHECKING to avoid circular imports
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vision.button_detector import ButtonConfig
    from vision.card_detector import ThemeConfig
    from vision.turn_detector import TurnDetectorConfig
    from vision.player_info import PlayerInfoConfig


# --------- Shared primitive types ---------
Rank = Literal["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
Suit = Literal["h", "d", "c", "s"]  # hearts, diamonds, clubs, spades
Card = Tuple[Rank, Suit]
Street = Literal["preflop", "flop", "turn", "river", "unknown"]
CardState = Literal["empty", "face", "back"]
PlayerRole = Literal[
    "BTN", "SB", "BB", "UTG", "HJ", "CO", "Leave"
]
Action = Literal["fold", "check", "call", "raise", "all-in"]

# --------- Snapshots and aggregate state ---------

@dataclass
class SlotSnapshot:
    """Snapshot of a single card slot (board/hero/opponent)."""
    name: str
    state: CardState
    card: str  # "Ah", "back", or "" when unknown/empty
    confidence: float = 0.0
    reason: str = ""  # e.g., "template", "face_unknown", "back", "empty"


@dataclass
class TurnUIState:
    """Action-related UI state detected from the table (vision-only)."""
    is_my_turn: bool
    confidence: float
    reason: Literal["color", "template", "none"]
    actions_available: List[Action]  # e.g., ["fold", "check", "call", "raise"]
    to_call: Optional[float] = None
    min_raise: Optional[float] = None
    max_raise: Optional[float] = None
    active_ratio: Optional[float] = None


@dataclass
class ActionsState:
    """Action-related state for the hero for making decision (decision layer input)."""
    is_my_turn: bool
    hero_hole: List[Card]  # [] if hidden/unknown
    board: List[Card]
    my_role: List[PlayerRole]
    my_stack: Optional[float]
    total_pot: Optional[float]
    current_street: Street
    opponent_num: int
    actions_available: List[Action]
    to_call: Optional[float] = None
    min_raise: Optional[float] = None
    max_raise: Optional[float] = None
    button_position: Optional[int] = None
    ante: float = 0.0
    opponent_name: Optional[str] = None


@dataclass
class PlayerSnapshot:
    """Summary of a single player's visible info at the table."""
    position: int
    name: str
    is_empty: bool
    has_cards: bool
    stack_amount: Optional[float]  # in chips; None if unknown
    betting_amount: Optional[float]
    role: Optional[PlayerRole] = None


@dataclass
class VisionState:
    """Composed state of the table derived from all detectors.

    This is the primary payload consumers should use.
    """
    table_id: Optional[str]
    street: Street
    button_player: Optional[str]  # name/key matching configured player boxes
    pot: Optional[int]
    board: List[SlotSnapshot]
    hero_cards: List[str]
    players: List[PlayerSnapshot]
    actions: TurnUIState
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# --------- Orchestrator API (not implemented) ---------

def compute_vision_state(
    image: Image.Image,
    *,
    button_cfg: Optional['ButtonConfig'] = None,
    card_theme: Optional['ThemeConfig'] = None,
    turn_cfg: Optional['TurnDetectorConfig'] = None,
    player_cfg: Optional['PlayerInfoConfig'] = None,
    table_id: Optional[str] = None,
) -> VisionState:
    """Compute an aggregated VisionState from a single table image.

    This is the main vision orchestrator that combines all detectors into a clean,
    coordinate-free state representation suitable for decision making.

    Args:
        image: RGB PIL image of poker table
        button_cfg: Button detection config (loads default if None)
        card_theme: Card detection theme (loads default if None) 
        turn_cfg: Turn detection config (loads default if None)
        player_cfg: Player info config (loads default if None)
        table_id: Optional table identifier

    Returns:
        VisionState with all detected information aggregated
        
    Note:
        - All coordinates are handled within vision detectors
        - Returns coordinate-free state suitable for decision layer
        - Gracefully handles detection failures with empty/None values
    """
    try:
        # Ensure RGB format
        img = image.convert("RGB") if image.mode != "RGB" else image
        
        # Load default configs
        button_cfg = button_cfg or _load_button_config()
        card_theme = card_theme or _load_card_theme()
        turn_cfg = turn_cfg or _load_turn_config()
        player_cfg = player_cfg or _load_player_config()
        
        # Run all detectors in parallel (conceptually)
        detections = _run_all_detectors(img, button_cfg, card_theme, turn_cfg, player_cfg)
        
        # Aggregate results into clean state
        return _build_vision_state(
            detections=detections,
            table_id=table_id,
            card_theme=card_theme
        )
        
    except Exception as e:
        # Return safe empty state on any failure
        return _create_empty_vision_state(table_id, str(e))


def _load_button_config():
    """Load default button detection config with error handling."""
    try:
        from vision.button_detector import load_button_config
        return load_button_config(None)
    except Exception:
        # Return minimal working config
        from vision.button_detector import ButtonConfig, ButtonDetectionConfig
        return ButtonConfig(
            button_detection=ButtonDetectionConfig(),
            player_positions=[]
        )


def _load_card_theme():
    """Load default card detection theme with error handling."""
    try:
        from vision.card_detector import load_theme
        return load_theme("config/card_detector.json")
    except Exception:
        # Return minimal working theme
        from vision.card_detector import ThemeConfig
        return ThemeConfig(board=[], hero=[], opponents=[])


def _load_turn_config():
    """Load default turn detector config with error handling.""" 
    try:
        from vision.turn_detector import load_config
        return load_config("config/turn_detector.json")
    except Exception:
        # Return minimal working config
        from vision.turn_detector import TurnDetectorConfig
        return TurnDetectorConfig()


def _load_player_config():
    """Load default player info config with error handling."""
    try:
        from vision.player_info import load_player_config
        return load_player_config(None)
    except Exception:
        # Return minimal working config
        from vision.player_info import PlayerInfoConfig
        return PlayerInfoConfig(player_boxes=[], pot_box=None)


def _run_all_detectors(
    img: Image.Image,
    button_cfg,
    card_theme, 
    turn_cfg,
    player_cfg
) -> Dict[str, Any]:
    """Run all vision detectors and collect results."""
    detections = {}
    
    # Button detection
    try:
        from vision.button_detector import detect_button_position
        detections["button"] = detect_button_position(img, button_cfg)
    except Exception as e:
        detections["button"] = {"error": str(e)}
    
    # Card detection
    try:
        from vision.card_detector import detect_cards
        detections["cards"] = detect_cards(img, card_theme)
    except Exception as e:
        detections["cards"] = {"error": str(e), "slots": []}
    
    # Turn detection
    try:
        from vision.turn_detector import detect_turn
        detections["turn"] = detect_turn(img, turn_cfg)
    except Exception as e:
        detections["turn"] = {"error": str(e), "is_my_turn": False, "confidence": 0.0}
    
    # Player info detection
    try:
        from vision.player_info import detect_player_info
        detections["players"] = detect_player_info(img, player_cfg)
    except Exception as e:
        detections["players"] = {"error": str(e), "players": []}
    
    return detections


def _build_vision_state(
    detections: Dict[str, Any],
    table_id: Optional[str],
    card_theme: ThemeConfig
) -> VisionState:
    """Build final VisionState from detector results."""
    
    # Process cards
    board_slots, hero_cards = _process_card_detections(
        detections.get("cards", {}), card_theme
    )
    
    # Process turn state
    turn_state = _process_turn_detections(detections.get("turn", {}))
    
    # Process players
    players = _process_player_detections(detections.get("players", {}))
    
    # Derive game state
    street = infer_street_from_board(board_slots)
    button_player = detections.get("button", {}).get("button_player")
    pot = _extract_pot_amount(detections.get("players", {}))
    
    # Collect diagnostics
    diagnostics = {
        "button": detections.get("button", {}).get("diagnostics", {}),
        "cards": detections.get("cards", {}).get("diagnostics", {}), 
        "turn": detections.get("turn", {}).get("diagnostics", {}),
        "players": detections.get("players", {}).get("diagnostics", {}),
        "errors": [v.get("error") for v in detections.values() if "error" in v]
    }
    
    return VisionState(
        table_id=table_id,
        street=street,
        button_player=button_player,
        pot=pot,
        board=board_slots,
        hero_cards=hero_cards,
        players=players,
        actions=turn_state,
        diagnostics=diagnostics
    )


def _process_card_detections(
    cards_det: Dict[str, Any], 
    card_theme: ThemeConfig
) -> Tuple[List[SlotSnapshot], List[str]]:
    """Process card detection results into board slots and hero cards."""
    slots = cards_det.get("slots", [])
    board_slots: List[SlotSnapshot] = []
    hero_cards: List[str] = []
    
    try:
        # Split slots by theme configuration
        board_count = len(card_theme.board)
        hero_count = len(card_theme.hero)
        
        # Process board cards
        for i, slot_data in enumerate(slots[:board_count]):
            board_slots.append(SlotSnapshot(
                name=slot_data.get("name", f"board_{i}"),
                state=slot_data.get("state", "empty"),
                card=slot_data.get("card", ""),
                confidence=float(slot_data.get("conf", 0.0)),
                reason=slot_data.get("reason", "")
            ))
        
        # Process hero cards
        hero_start = board_count
        hero_end = board_count + hero_count
        for slot_data in slots[hero_start:hero_end]:
            card = slot_data.get("card", "")
            if card and card != "back":
                hero_cards.append(card)
                
    except Exception:
        # Return empty on any parsing error
        pass
        
    return board_slots, hero_cards


def _process_turn_detections(turn_det: Dict[str, Any]) -> TurnUIState:
    """Process turn detection results into TurnUIState."""
    return TurnUIState(
        is_my_turn=bool(turn_det.get("is_my_turn", False)),
        confidence=float(turn_det.get("confidence", 0.0)),
        reason=turn_det.get("reason", "none"),
        actions_available=[],  # TODO: Extract from button detection
        active_ratio=turn_det.get("active_ratio")
    )


def _process_player_detections(players_det: Dict[str, Any]) -> List[PlayerSnapshot]:
    """Process player detection results into PlayerSnapshot list."""
    players: List[PlayerSnapshot] = []
    
    for player_data in players_det.get("players", []):
        try:
            players.append(PlayerSnapshot(
                position=int(player_data.get("position", -1)),
                name=str(player_data.get("name", "")),
                is_empty=bool(player_data.get("is_empty", False)),
                has_cards=bool(player_data.get("has_cards", False)),
                stack_amount=_parse_money_amount(player_data.get("stack_amount")),
                betting_amount=_parse_money_amount(player_data.get("betting_amount")),
                role=None  # TODO: Derive from button position
            ))
        except Exception:
            continue  # Skip malformed player data
            
    return players


def _extract_pot_amount(players_det: Dict[str, Any]) -> Optional[int]:
    """Extract pot amount from player detection results."""
    pot_val = players_det.get("pot_amount")
    if pot_val:
        return _parse_money_amount(pot_val)
    return None


def _parse_money_amount(value: Any) -> Optional[float]:
    """Parse money amount from various string formats."""
    if not value:
        return None
    try:
        clean_str = str(value).replace("$", "").replace(",", "").strip()
        return float(clean_str) if clean_str else None
    except (ValueError, AttributeError):
        return None


def _create_empty_vision_state(table_id: Optional[str], error: str) -> VisionState:
    """Create a safe empty VisionState for error cases."""
    return VisionState(
        table_id=table_id,
        street="unknown",
        button_player=None,
        pot=None,
        board=[],
        hero_cards=[],
        players=[],
        actions=TurnUIState(
            is_my_turn=False,
            confidence=0.0,
            reason="error",
            actions_available=[]
        ),
        diagnostics={"error": error}
    )


def infer_street_from_board(board_slots: List[SlotSnapshot]) -> Street:
    """Infer betting street based on visible board cards.

    Inputs:
    - board_slots: Slot snapshots for the community board positions, in order.

    Output:
    - One of: "preflop" (0 cards), "flop" (≥3 cards), "turn" (4 cards),
      "river" (5 cards), or "unknown" if uncertain.

    Note: Uses visible face-up community cards to infer street.
    """
    try:
        # Card detector now reports presence as state == "card"
        face_count = sum(1 for s in board_slots if s.state == "card")
    except Exception:
        return "unknown"

    if face_count <= 0:
        return "preflop"
    if face_count >= 5:
        return "river"
    if face_count == 4:
        return "turn"
    if face_count >= 3:
        return "flop"
    return "unknown"


def map_player_roles(
    players: List[PlayerSnapshot],
    *,
    button_player: Optional[str],
    seating_order: Optional[List[str]] = None,
) -> List[PlayerSnapshot]:
    """Assign positional roles (SB/BB/UTG/...) relative to the dealer button.

    Inputs:
    - players: Player snapshots (at least include `position` and an identifier such as `name`).
    - button_player: Identifier for the player holding the button (e.g., configured name/seat).
    - seating_order: Optional canonical order of configured seat identifiers (clockwise).

    Output:
    - Returns a new list of PlayerSnapshot with `role` fields populated when derivable.

    Note: Placeholder – returns players unchanged. Future: assign roles based on button.
    """
    return players


def detect_actions_state(
    image: Image.Image,
    *,
    turn_cfg: Optional['TurnDetectorConfig'] = None,
) -> ActionsState:
    """Detect hero action state and available actions from the table image.

    Args:
        image: PIL image of the poker table
        turn_cfg: Optional turn detection configuration

    Returns:
        ActionsState with turn detection and placeholder action fields
        
    Note: 
        Minimal implementation wrapping turn detection; many fields left as None/empty.
        Future enhancement should extract available actions and betting amounts.
    """
    from vision.turn_detector import load_config as load_turn_config, detect_turn

    cfg = turn_cfg or load_turn_config("config/turn_detector.json")
    det = detect_turn(image, cfg)

    # Decision-layer ActionsState requires more context; here we provide a minimal shell.
    ui_actions = []  # Unknown without further parsing of buttons
    return ActionsState(
        is_my_turn=bool(det.get("is_my_turn", False)),
        hero_hole=[],
        board=[],
        my_role=[],
        my_stack=None,
        total_pot=None,
        current_street="unknown",
        opponent_num=0,
        actions_available=ui_actions,
        to_call=None,
        min_raise=None,
        max_raise=None,
        button_position=None,
        ante=0.0,
        opponent_name=None,
    )


def overlay_vision_state(image: Image.Image, state: VisionState) -> Image.Image:
    """Render an overlay image visualizing the current VisionState.

    Args:
        image: Base PIL image of the table
        state: Computed VisionState with detection results

    Returns:
        New PIL image with text overlay summarizing game state
        
    Note: 
        Coordinate-free overlay using only text summary.
        For detailed visual overlays, use vision-specific overlay functions.
    """
    from PIL import ImageDraw

    base = image.convert("RGB") if image.mode != "RGB" else image.copy()
    # Minimal, coordinate-free overlay: just textual summary.
    try:
        draw = ImageDraw.Draw(base)
        txt = (
            f"Street:{state.street}  BTN:{state.button_player or '-'}  "
            f"Turn:{state.actions.is_my_turn}  Pot:{state.pot if state.pot is not None else '-'}"
        )
        draw.text((6, 6), txt, fill=(255, 255, 255))
    except Exception:
        pass
    return base

#!/usr/bin/env python3
"""
Test integrated OCR functionality in vision modules.

Allows optional CLI image path when run as a script:
    python tests/test_integrated_ocr.py --image /path/to/screenshot.png
or
    python tests/test_integrated_ocr.py /path/to/screenshot.png
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image
from src.vision.player_info import detect_player_info, load_player_config
from src.vision.button_detector import load_button_config, detect_button_position
from src.vision.card_detector import load_theme, detect_cards, detect_board_cards, detect_hero_cards

# Will be set by __main__ if an image path is provided via CLI
_cli_image_path: Path | None = None
# Optional controls for board validation
_min_board_conf: float | None = None
_expected_board_count: int | None = None
_strict_board: bool = False


def test_integrated_player_info_ocr():
    """Test that player info detection now uses real OCR."""
    print("🎯 Testing Integrated OCR in Player Info")
    print("=" * 45)
    
    # Load config
    config = load_player_config()
    print(f"Loaded config with {len(config.player_boxes)} player positions")
    
    # Resolve test image
    debug_imgs_dir = Path(__file__).parent / "debug" / "imgs"
    image_path: Path | None = None

    # Prefer CLI-provided image path when present
    if _cli_image_path is not None:
        image_path = _cli_image_path
        if not image_path.exists():
            print(f"❌ Provided image path does not exist: {image_path}")
            return False
    else:
        # Fallback: first PNG in tests/debug/imgs
        image_files = sorted(debug_imgs_dir.glob("*.png"))
        if not image_files:
            print("❌ No test images found in tests/debug/imgs and no CLI image provided")
            return False
        image_path = image_files[0]

    # Open the image
    test_image = Image.open(str(image_path))
    print(f"✅ Testing with: {test_image.filename}")

    # Run player detection with OCR integration
    print("\nRunning player detection with integrated OCR...")
    result = detect_player_info(test_image, config)

    # Also detect button position for is_button flag
    try:
        btn_cfg = load_button_config(None)
        btn_result = detect_button_position(test_image, btn_cfg)
        button_player_cfg_name = btn_result.get('button_player')  # e.g., 'position_4'
    except Exception as e:
        print(f"⚠️  Button detection failed: {e}")
        btn_result = {"positions": [], "button_player": None}
        button_player_cfg_name = None

    # Map button cfg name to player position index via player config
    button_pos_index = None
    if button_player_cfg_name:
        try:
            for pb in config.player_boxes:
                if pb.name == button_player_cfg_name:
                    button_pos_index = pb.position
                    break
        except Exception:
            button_pos_index = None

    # Detect board cards using the hybrid approach (HSV presence + OCR rank + color suit)
    board_cards = []
    board_slots_detail = []
    try:
        theme = load_theme("config/card_detector.json")
        board_result = detect_board_cards(test_image, theme)

        # Build board slots by name and in configured order
        board_names = [s.name for s in theme.board]
        slots_by_name = {s.get('name'): s for s in board_result.get('slots', [])}
        for name in board_names:
            s = slots_by_name.get(name)
            if not s:
                continue
            # Append the raw card string ("Ah" or "") - no "back" for board cards
            board_cards.append(s.get('card', ''))
            board_slots_detail.append({
                'name': s.get('name', ''),
                'state': s.get('state', ''),
                'card': s.get('card', ''),
                'conf': s.get('conf', 0.0),
                'reason': s.get('reason', '')
            })
    except Exception as e:
        print(f"⚠️  Board card detection failed: {e}")
        board_cards = []
        board_slots_detail = []
    
    # Detect hero cards using rotation OCR for angled cards
    hero_cards = []
    hero_slots_detail = []
    try:
        hero_result = detect_hero_cards(test_image, theme)
        
        # Build hero slots by name and in configured order
        hero_names = [s.name for s in theme.hero]
        hero_slots_by_name = {s.get('name'): s for s in hero_result.get('slots', [])}
        for name in hero_names:
            s = hero_slots_by_name.get(name)
            if not s:
                continue
            # Append the raw card string ("Ah", "back", or "")
            hero_cards.append(s.get('card', ''))
            hero_slots_detail.append({
                'name': s.get('name', ''),
                'state': s.get('state', ''),
                'card': s.get('card', ''),
                'conf': s.get('conf', 0.0),
                'reason': s.get('reason', '')
            })
    except Exception as e:
        print(f"⚠️  Hero card detection failed: {e}")
        hero_cards = []
        hero_slots_detail = []
    
    # Build accepted and effective board cards based on optional filters
    accepted_board_cards = []
    for s in board_slots_detail:
        c = s.get('card', '')
        conf = float(s.get('conf', 0.0) or 0.0)
        state = s.get('state', '')
        if state != 'card':
            c = ''
        if _min_board_conf is not None and conf < _min_board_conf:
            c = ''
        accepted_board_cards.append(c)

    effective_board_cards = list(accepted_board_cards)
    if _expected_board_count is not None:
        for i in range(len(effective_board_cards)):
            if i >= _expected_board_count:
                effective_board_cards[i] = ''
    
    print(f"\n📊 Detection Results:")
    print(f"Total players detected: {result.get('total_players', 0)}")
    print(f"Empty seats: {result.get('empty_seats', 0)}")
    print(f"Players with cards: {result.get('players_with_cards', 0)}")
    print(f"Pot amount: {result.get('pot_amount', 'N/A')}")
    print(f"Button player: {btn_result.get('button_player') or 'N/A'}" + (f" (position {button_pos_index})" if button_pos_index is not None else ""))
    print(f"Board cards (raw): {board_cards if board_cards else '[]'}")
    print(f"Board cards (accepted): {accepted_board_cards if accepted_board_cards else '[]'}")
    print(f"Board cards (effective): {effective_board_cards if effective_board_cards else '[]'}")
    print(f"Hero cards: {hero_cards if hero_cards else '[]'}")
    if board_slots_detail:
        print("Board slot details:")
        for i, s in enumerate(board_slots_detail, 1):
            reason = s['reason']
            # Explain the new hybrid approach reason codes
            if reason == 'hybrid_detection':
                reason_desc = "HSV+OCR success"
            elif reason == 'card_present_unreadable':
                reason_desc = "HSV detected card, OCR failed"
            elif reason == 'empty':
                reason_desc = "No card detected by HSV"
            else:
                reason_desc = reason
            print(f"  {i}. {s['name']}: state={s['state']} card='{s['card']}' conf={s['conf']:.2f} reason={reason_desc}")
    
    if hero_slots_detail:
        print("Hero card details:")
        for i, s in enumerate(hero_slots_detail, 1):
            reason = s['reason']
            # Explain hero card reason codes
            if reason == 'variance+suit+OCR success':
                reason_desc = "rotation OCR success"
            elif reason == 'suit detected, OCR failed on rank':
                reason_desc = "suit detected, rotation OCR failed"
            elif reason == 'back':
                reason_desc = "face-down card"
            elif reason == 'empty':
                reason_desc = "no card detected"
            else:
                reason_desc = reason
            print(f"  {i}. {s['name']}: state={s['state']} card='{s['card']}' conf={s['conf']:.2f} reason={reason_desc}")
    
    # Show individual player results
    players = result.get('players', [])
    print(f"\n👥 Individual Players:")
    
    for i, player in enumerate(players):  # Show all players
        pos = player.get('position', i+1)
        name = player.get('name', 'Unknown')
        stack = player.get('stack_amount', 'N/A')
        betting = player.get('betting_amount', 'N/A')
        is_empty = player.get('is_empty', True)
        has_cards = player.get('has_cards', False)
        is_btn = (button_pos_index is not None and pos == button_pos_index)
        
        print(f"\n  Position {pos}:")
        print(f"    Name: '{name}'")
        print(f"    Stack: {stack}")
        print(f"    Betting: {betting}")
        print(f"    Empty: {is_empty}")
        print(f"    Has Cards: {has_cards}")
        print(f"    All-in: {player.get('is_all_in', False)}")
        print(f"    Is Button: {is_btn}")
        
        # Show if we got real OCR data
        if name and name != 'KNOWN' and not is_empty:
            print(f"    ✅ Real player name detected!")
        if isinstance(stack, (int, float)) and stack > 0:
            print(f"    ✅ Real stack amount parsed!")
    
    # Strict checks for board count if requested
    strict_violation = False
    if _expected_board_count is not None:
        extras = [i + 1 for i, c in enumerate(accepted_board_cards) if i >= _expected_board_count and c]
        if extras:
            msg = f"Detected extra board cards beyond expected count ({_expected_board_count}): positions {extras}"
            if _strict_board:
                print(f"❌ {msg}")
                strict_violation = True
            else:
                print(f"⚠️  {msg}")

    print(f"\n✅ Integration test completed!")
    
    # Check if we got any real OCR results
    real_names = [p['name'] for p in players if p.get('name') and p['name'] not in ['KNOWN', '', 'Unknown'] and not p.get('is_empty', True)]
    real_stacks = [p['stack_amount'] for p in players if isinstance(p.get('stack_amount'), (int, float)) and p['stack_amount'] > 0]
    
    print(f"\n📈 OCR Success Summary:")
    print(f"Real names extracted: {len(real_names)} - {real_names}")
    print(f"Real stacks parsed: {len(real_stacks)} - {real_stacks}")
    all_in_positions = [p.get('position', i+1) for i, p in enumerate(players) if p.get('is_all_in')]
    print(f"ALL-IN detected: {len(all_in_positions)} - {all_in_positions}")
    
    if strict_violation:
        return False

    if real_names or real_stacks:
        print("🎉 SUCCESS: Integrated OCR is working!")
        return True
    else:
        print("⚠️  OCR integration may need adjustment")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integrated OCR test runner")
    parser.add_argument("image", nargs="?", help="Path to a table screenshot image")
    parser.add_argument("--image", "-i", dest="image_opt", help="Path to a table screenshot image")
    parser.add_argument("--expected-board", type=int, choices=[0, 1, 2, 3, 4, 5], help="Expected number of board cards present")
    parser.add_argument("--strict-board", action="store_true", help="Fail if more than expected board cards detected")
    parser.add_argument("--min-board-conf", type=float, help="Minimum confidence to accept a board card [0-1]")
    args = parser.parse_args()

    # Determine image path from either positional or --image
    chosen = args.image_opt or args.image
    if chosen:
        _cli_image_path = Path(chosen).expanduser().resolve()

    # Optional board constraints
    if args.expected_board is not None:
        _expected_board_count = int(args.expected_board)
    _strict_board = bool(args.strict_board)
    if args.min_board_conf is not None:
        _min_board_conf = float(args.min_board_conf)

    ok = test_integrated_player_info_ocr()
    sys.exit(0 if ok else 1)

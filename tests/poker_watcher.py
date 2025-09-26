#!/usr/bin/env python3
"""
Poker Game Watcher - Monitors your poker game with customizable intervals
Shows: Board cards, Total pot, Your cards only
Usage: python poker_watcher.py [--interval SECONDS]
"""

import sys
import time
import threading
import argparse
from pathlib import Path
from datetime import datetime
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vision.screenshot import ScreenCapture
from src.vision.player_info import detect_player_info, load_player_config
from src.vision.card_detector import load_theme, detect_board_cards, detect_hero_cards

class PokerWatcher:
    def __init__(self, update_interval=10):
        self.running = False
        self.update_interval = update_interval
        self.verbose = False
        self.save_errors = True  # Default to saving error images
        self.screen_capture = ScreenCapture()
        self.player_config = load_player_config()
        self.card_theme = load_theme("config/card_detector.json")
        
        # Create error directory for saving problematic images
        self.error_dir = Path("tests/error")
        self.error_dir.mkdir(parents=True, exist_ok=True)
        
        print("🎯 Poker Watcher Initialized")
        print("📋 Loaded configs:")
        print(f"  - Player positions: {len(self.player_config.player_boxes)}")
        print(f"  - Board card slots: {len(self.card_theme.board)}")
        print(f"  - Hero card slots: {len(self.card_theme.hero)}")
        print(f"  - Update interval: {self.update_interval} seconds")
        if self.save_errors:
            print(f"  - Error images: {self.error_dir}")
        else:
            print(f"  - Error saving: Disabled")
        print()

    def take_screenshot(self):
        """Take a screenshot using your vision module."""
        try:
            # First try to find GGPoker windows
            tables = self.screen_capture.capture_all_ggpoker_tables()
            if tables:
                # Use the first poker table found
                return tables[0]["image"]
            else:
                # Fallback to full screen if no poker table found
                return self.screen_capture.capture_full_screen()
        except Exception as e:
            print(f"❌ Screenshot failed: {e}")
            return None

    def detect_game_state(self, image):
        """Detect current game state from image with timing."""
        detection_start = time.time()
        
        try:
            # Detect player info (includes pot)
            player_start = time.time()
            player_result = detect_player_info(image, self.player_config)
            pot_amount = player_result.get('pot_amount', 0)
            player_time = time.time() - player_start
            
            # Detect board cards
            board_start = time.time()
            board_result = detect_board_cards(image, self.card_theme)
            board_cards = []
            for slot in board_result.get('slots', []):
                if slot.get('state') == 'card' and slot.get('card'):
                    board_cards.append(slot['card'])
                else:
                    board_cards.append('')
            board_time = time.time() - board_start
            
            # Detect hero cards (your cards)
            hero_start = time.time()
            hero_result = detect_hero_cards(image, self.card_theme)
            hero_cards = []
            for slot in hero_result.get('slots', []):
                if slot.get('state') == 'card' and slot.get('card') and slot.get('card') != 'back':
                    hero_cards.append(slot['card'])
                elif slot.get('state') == 'card' and slot.get('card') == 'back':
                    hero_cards.append('🂠')  # Card back symbol
                else:
                    hero_cards.append('')
            hero_time = time.time() - hero_start
            
            total_detection_time = time.time() - detection_start
            
            return {
                'pot_amount': pot_amount,
                'board_cards': board_cards,
                'hero_cards': hero_cards,
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'timing': {
                    'total': total_detection_time,
                    'player': player_time,
                    'board': board_time,
                    'hero': hero_time
                }
            }
            
        except Exception as e:
            print(f"❌ Detection failed: {e}")
            return None
    
    def check_and_save_error_image(self, state, screenshot):
        """Check for OCR errors and save screenshot for debugging."""
        if not state or not screenshot or not self.save_errors:
            return
        
        error_found = False
        error_details = []
        
        # Check board cards for missing ranks (suit detected but no rank)
        board_cards = state.get('board_cards', [])
        for i, card in enumerate(board_cards):
            if card and '?' in card:  # Card detected but rank failed
                error_found = True
                error_details.append(f"board_slot_{i+1}_{card}")
        
        # Check hero cards for missing ranks
        hero_cards = state.get('hero_cards', [])
        for i, card in enumerate(hero_cards):
            if card and '?' in card:  # Card detected but rank failed
                error_found = True  
                error_details.append(f"hero_slot_{i+1}_{card}")
        
        # Save screenshot if errors found
        if error_found:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            error_info = "_".join(error_details)
            filename = f"ocr_error_{timestamp}_{error_info}.png"
            
            try:
                screenshot.save(self.error_dir / filename)
                
                # Create a summary file with details
                summary_file = self.error_dir / f"ocr_error_{timestamp}_summary.txt"
                with open(summary_file, 'w') as f:
                    f.write(f"OCR Error Detection Report\n")
                    f.write(f"Timestamp: {timestamp}\n")
                    f.write(f"Image: {filename}\n")
                    f.write(f"Errors found: {len(error_details)}\n\n")
                    f.write(f"Board cards: {board_cards}\n")
                    f.write(f"Hero cards: {hero_cards}\n\n")
                    f.write(f"Error details:\n")
                    for detail in error_details:
                        f.write(f"  - {detail}\n")
                
                if self.verbose:
                    print(f"\n🚨 OCR Error detected! Saved: {filename}")
                else:
                    # Show brief error notification
                    print(f" 🚨 OCR Error saved!", end="")
                
            except Exception as e:
                print(f"\n❌ Failed to save error image: {e}")
        
        return error_found

    def format_cards(self, cards):
        """Format card list for display."""
        if not cards or all(not card for card in cards):
            return "[ - - - - - ]"
        
        formatted = []
        for card in cards:
            if card:
                formatted.append(card)
            else:
                formatted.append("-")
        
        return f"[ {' '.join(formatted)} ]"

    def format_hero_cards(self, cards):
        """Format hero cards for display."""
        if not cards or all(not card for card in cards):
            return "[ - - ]"
        
        formatted = []
        for card in cards:
            if card:
                formatted.append(card)
            else:
                formatted.append("-")
        
        return f"[ {' '.join(formatted)} ]"

    def print_game_state(self, state):
        """Print the current game state with timing information."""
        if not state:
            print(f"⚠️  {datetime.now().strftime('%H:%M:%S')} - Detection failed")
            return
        
        timestamp = state['timestamp']
        pot = state['pot_amount'] if state['pot_amount'] is not None else 0
        board = self.format_cards(state['board_cards'])
        hero = self.format_hero_cards(state['hero_cards'])
        
        # Format timing info
        timing = state.get('timing', {})
        total_time = timing.get('total_with_screenshot', timing.get('total', 0))
        timing_str = f"⏱️ {total_time:.2f}s"
        
        if self.verbose:
            # Show detailed timing breakdown
            screenshot_time = timing.get('screenshot', 0)
            player_time = timing.get('player', 0)
            board_time = timing.get('board', 0)
            hero_time = timing.get('hero', 0)
            
            print(f"\r{timestamp} | 💰 Pot: ${pot:<8} | 🃏 Board: {board:<20} | 👤 You: {hero:<12} | {timing_str}")
            print(f"    📸 Screenshot: {screenshot_time:.3f}s | 👥 Player: {player_time:.3f}s | 🃏 Board: {board_time:.3f}s | 🂡 Hero: {hero_time:.3f}s", end="")
            print()  # New line for next update
        else:
            # Compact single line display
            print(f"\r{timestamp} | 💰 Pot: ${pot:<8} | 🃏 Board: {board:<20} | 👤 You: {hero:<12} | {timing_str}", end="", flush=True)

    def watch_loop(self):
        """Main watching loop."""
        print(f"🔄 Starting poker watch (every {self.update_interval} seconds)")
        print("📱 Press Ctrl+C to stop\n")
        
        try:
            while self.running:
                loop_start = time.time()
                
                # Take screenshot with timing
                screenshot_start = time.time()
                screenshot = self.take_screenshot()
                screenshot_time = time.time() - screenshot_start
                
                if screenshot:
                    # Detect game state (already includes detection timing)
                    state = self.detect_game_state(screenshot)
                    
                    # Add screenshot timing to state
                    if state:
                        state['timing']['screenshot'] = screenshot_time
                        state['timing']['total_with_screenshot'] = state['timing']['total'] + screenshot_time
                    
                    # Check for OCR errors and save image if needed
                    error_found = self.check_and_save_error_image(state, screenshot)
                    
                    self.print_game_state(state)
                else:
                    print(f"❌ Screenshot failed at {datetime.now().strftime('%H:%M:%S')}")
                
                # Wait for the specified interval
                time.sleep(self.update_interval)
                
        except KeyboardInterrupt:
            print("\n\n🛑 Stopping poker watcher...")
            self.running = False
        except Exception as e:
            print(f"\n❌ Watcher error: {e}")
            self.running = False

    def start(self):
        """Start the poker watcher."""
        if self.running:
            print("⚠️  Watcher is already running!")
            return
        
        self.running = True
        
        # Start in a separate thread so we can handle Ctrl+C
        watcher_thread = threading.Thread(target=self.watch_loop)
        watcher_thread.daemon = True
        watcher_thread.start()
        
        try:
            # Keep main thread alive
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n🛑 Stopping poker watcher...")
            self.running = False
            
    def stop(self):
        """Stop the poker watcher."""
        self.running = False

def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Poker Game Watcher - Monitor your poker game in real-time",
        epilog="""
Examples:
  %(prog)s                    # Update every 10 seconds (default)
  %(prog)s -i 5               # Update every 5 seconds
  %(prog)s --interval 2.5     # Update every 2.5 seconds
  %(prog)s -i 1 -v            # Update every second with detailed timing
  %(prog)s --no-error-save    # Disable error image saving
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--interval', '-i',
        type=float,
        default=10.0,
        help='Update interval in seconds (supports decimals, e.g., 2.5)'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show detailed timing breakdown'
    )
    parser.add_argument(
        '--no-error-save',
        action='store_true',
        help='Disable automatic error image saving'
    )
    
    args = parser.parse_args()
    
    # Validate interval
    if args.interval <= 0:
        print("❌ Error: Update interval must be greater than 0")
        sys.exit(1)
    
    print("🃏 Poker Game Watcher")
    print("=" * 50)
    
    if args.verbose:
        print(f"⚙️  Verbose mode enabled - detailed timing will be shown")
    
    print(f"📊 Update interval: {args.interval} seconds")
    if args.interval != 10.0:
        print(f"💡 Tip: Use --help to see all available options")
    
    try:
        watcher = PokerWatcher(update_interval=args.interval)
        watcher.verbose = args.verbose
        watcher.save_errors = not args.no_error_save
        watcher.start()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
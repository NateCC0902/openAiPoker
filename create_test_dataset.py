#!/usr/bin/env python3
"""
Create a comprehensive test dataset from all available poker images.
Allows manual input of correct answers for validation testing.
"""

import sys
import json
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from PIL import Image
from src.vision.card_detector import load_theme, detect_board_cards, detect_hero_cards

class PokerTestDatasetCreator:
    def __init__(self):
        self.test_data = []
        self.theme = load_theme("config/card_detector.json")
        
    def find_all_images(self):
        """Find all poker images in the project."""
        image_paths = []
        
        # Standard test images
        test_dirs = [
            "tests/debug/imgs",
            "tests/error", 
            "tests/images",  # if exists
            "debug_ocr",     # if exists
            "debug_hero_angles",  # if exists
            "debug_hero_preprocessing",  # if exists
            "debug_hero_ranks",  # if exists
            "debug_js",      # if exists
        ]
        
        for dir_name in test_dirs:
            dir_path = Path(dir_name)
            if dir_path.exists():
                # Find PNG images
                for img_path in dir_path.glob("*.png"):
                    if not img_path.name.startswith("."):  # Skip hidden files
                        image_paths.append(img_path)
        
        print(f"Found {len(image_paths)} images across all directories")
        return sorted(image_paths)
    
    def detect_cards(self, image_path):
        """Run card detection on an image."""
        try:
            image = Image.open(image_path)
            
            # Detect board cards
            board_result = detect_board_cards(image, self.theme)
            board_cards = []
            for slot in board_result.get('slots', []):
                if slot.get('state') == 'card' and slot.get('card'):
                    board_cards.append(slot['card'])
                else:
                    board_cards.append('')
            
            # Detect hero cards  
            hero_result = detect_hero_cards(image, self.theme)
            hero_cards = []
            for slot in hero_result.get('slots', []):
                if slot.get('state') == 'card' and slot.get('card') and slot.get('card') != 'back':
                    hero_cards.append(slot['card'])
                elif slot.get('state') == 'card' and slot.get('card') == 'back':
                    hero_cards.append('back')
                else:
                    hero_cards.append('')
            
            return {
                'board_cards': board_cards,
                'hero_cards': hero_cards,
                'success': True
            }
            
        except Exception as e:
            return {
                'board_cards': [],
                'hero_cards': [],
                'success': False,
                'error': str(e)
            }
    
    def get_manual_input(self, image_path, detected_result):
        """Get manual input for correct answers."""
        print(f"\n📸 Image: {image_path.name}")
        print(f"📁 Location: {image_path.parent}")
        
        if detected_result['success']:
            print(f"🤖 AI Detected Board: {detected_result['board_cards']}")
            print(f"🤖 AI Detected Hero:  {detected_result['hero_cards']}")
        else:
            print(f"❌ Detection failed: {detected_result.get('error', 'Unknown error')}")
            print(f"🤖 AI Detected Board: []")
            print(f"🤖 AI Detected Hero:  []")
        
        print("\n" + "="*60)
        print("Please provide the CORRECT answers:")
        print("Format: Card as 'rank+suit' (e.g., As, 2h, 10d, Jc)")
        print("Use 'back' for face-down cards, '' or '-' for empty slots")
        print("Enter 'skip' to skip this image")
        print("="*60)
        
        # Get board cards
        board_input = input("✋ Board cards (5 cards, space-separated): ").strip()
        if board_input.lower() == 'skip':
            return None
        
        # Get hero cards  
        hero_input = input("👤 Hero cards (2 cards, space-separated): ").strip()
        
        # Parse inputs
        def parse_cards(input_str, expected_count):
            if not input_str:
                return [''] * expected_count
            
            cards = input_str.split()
            # Pad with empty strings if not enough cards provided
            while len(cards) < expected_count:
                cards.append('')
            
            # Clean up cards (handle different empty representations)
            cleaned_cards = []
            for card in cards[:expected_count]:
                if card in ['-', 'empty', 'none']:
                    cleaned_cards.append('')
                else:
                    cleaned_cards.append(card)
            
            return cleaned_cards
        
        correct_board = parse_cards(board_input, 5)
        correct_hero = parse_cards(hero_input, 2)
        
        return {
            'board_cards': correct_board,
            'hero_cards': correct_hero
        }
    
    def create_dataset(self):
        """Create the test dataset with manual input."""
        print("🎯 Poker Test Dataset Creator")
        print("=" * 50)
        
        image_paths = self.find_all_images()
        
        if not image_paths:
            print("❌ No images found!")
            return
        
        print(f"Found {len(image_paths)} images to process")
        print("\nProcessing images (press Ctrl+C to stop and save current progress)...")
        
        try:
            for i, image_path in enumerate(image_paths, 1):
                print(f"\n🔄 Processing {i}/{len(image_paths)}")
                
                # Run AI detection
                detected_result = self.detect_cards(image_path)
                
                # Get manual input
                manual_result = self.get_manual_input(image_path, detected_result)
                
                if manual_result is None:  # User chose to skip
                    print("⏭️  Skipped")
                    continue
                
                # Create test case
                test_case = {
                    'image_path': str(image_path),
                    'image_name': image_path.name,
                    'directory': str(image_path.parent),
                    'detected_board': detected_result['board_cards'],
                    'detected_hero': detected_result['hero_cards'],
                    'correct_board': manual_result['board_cards'],
                    'correct_hero': manual_result['hero_cards'],
                    'detection_success': detected_result['success'],
                    'timestamp': datetime.now().isoformat()
                }
                
                self.test_data.append(test_case)
                
                # Show progress
                print(f"✅ Added test case {len(self.test_data)}")
                
                # Auto-save every 10 images
                if len(self.test_data) % 10 == 0:
                    self.save_dataset(auto_save=True)
        
        except KeyboardInterrupt:
            print(f"\n\n🛑 Interrupted by user")
        
        # Final save
        if self.test_data:
            self.save_dataset()
        else:
            print("❌ No test data created")
    
    def save_dataset(self, auto_save=False):
        """Save the test dataset to JSON file."""
        if not self.test_data:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"poker_test_dataset_{timestamp}.json"
        
        if auto_save:
            filename = f"poker_test_dataset_autosave_{timestamp}.json"
        
        output_path = Path("tests") / filename
        
        dataset = {
            'metadata': {
                'created_at': datetime.now().isoformat(),
                'total_images': len(self.test_data),
                'version': '1.0'
            },
            'test_cases': self.test_data
        }
        
        with open(output_path, 'w') as f:
            json.dump(dataset, f, indent=2)
        
        save_type = "Auto-saved" if auto_save else "Saved"
        print(f"💾 {save_type} dataset: {output_path}")
        print(f"📊 Total test cases: {len(self.test_data)}")

def main():
    creator = PokerTestDatasetCreator()
    creator.create_dataset()

if __name__ == "__main__":
    main()
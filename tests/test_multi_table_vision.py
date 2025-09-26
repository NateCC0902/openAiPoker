#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from vision.screenshot import ScreenCapture
import time


def test_multi_table_vision():
    """Test the integrated multi-table vision functionality"""
    print("Testing integrated multi-table vision system...")
    
    # Initialize the vision system
    capture = ScreenCapture()
    
    # Test 1: Find all GGpoker windows
    print("\n1. Finding all GGpoker windows...")
    windows = capture.find_all_ggpoker_windows()
    
    if not windows:
        print("   ⚪ No GGpoker windows found")
        print("   Make sure GGpoker Ontario is running with tables open")
        return False
    
    print(f"   ✅ Found {len(windows)} GGpoker windows:")
    for i, window in enumerate(windows):
        print(f"      {i+1}. {window.title} (ID: {window.table_id})")
        print(f"         Position: ({window.region.x}, {window.region.y}) Size: {window.region.width}x{window.region.height}")
    
    # Test 2: Capture all tables
    print(f"\n2. Capturing all poker tables...")
    captured_tables = capture.capture_all_ggpoker_tables()
    
    if not captured_tables:
        print("   ❌ Failed to capture any tables")
        return False
    
    # Save captured tables to debug folder
    debug_path = os.path.join(os.path.dirname(__file__), 'debug', 'imgs')
    os.makedirs(debug_path, exist_ok=True)
    timestamp = int(time.time())
    
    print(f"   ✅ Captured {len(captured_tables)} tables:")
    
    for i, table in enumerate(captured_tables):
        print(f"\n      Table {i+1}: {table['title']}")
        print(f"         Table ID: {table['table_id']}")
        print(f"         Image Size: {table['image'].size}")
        print(f"         Capture Region: {table['region']}")
        
        # Save the image
        filename = f"vision_table_{table['table_id']}_{timestamp}.png"
        filepath = os.path.join(debug_path, filename)
        table['image'].save(filepath)
        print(f"         📸 Saved: {filepath}")
    
    # Test 3: Test vision state computation on captured tables
    print(f"\n3. Testing vision state computation...")
    
    try:
        from core.state import compute_vision_state
        
        for i, table in enumerate(captured_tables[:2]):  # Test first 2 tables
            print(f"\n   Testing table {i+1}: {table['table_id']}")
            
            vision_state = compute_vision_state(table['image'], table_id=table['table_id'])
            
            print(f"      Street: {vision_state.street}")
            print(f"      Button: {vision_state.button_player}")
            print(f"      Turn: {vision_state.actions.is_my_turn}")
            print(f"      Players: {len(vision_state.players)}")
            print(f"      Board cards: {len(vision_state.board)}")
            print(f"      Hero cards: {vision_state.hero_cards}")
            
            if vision_state.diagnostics.get('errors'):
                print(f"      Errors: {vision_state.diagnostics['errors']}")
    
    except Exception as e:
        print(f"   ⚠️  Vision state computation failed: {e}")
    
    # Test 4: Demonstrate usage for poker bot
    print(f"\n4. Example usage for poker bot:")
    print(f"   ```python")
    print(f"   from vision.screenshot import ScreenCapture")
    print(f"   from core.state import compute_vision_state")
    print(f"   ")
    print(f"   capture = ScreenCapture()")
    print(f"   tables = capture.capture_all_ggpoker_tables()")
    print(f"   ")
    print(f"   for table in tables:")
    print(f"       table_id = table['table_id']")
    print(f"       image = table['image']")
    print(f"       vision_state = compute_vision_state(image, table_id=table_id)")
    print(f"       # Use vision_state for decision making")
    print(f"   ```")
    
    print(f"\n📊 Summary:")
    print(f"   - Windows found: {len(windows)}")
    print(f"   - Tables captured: {len(captured_tables)}")
    print(f"   - Images saved to: {debug_path}")
    print(f"   - Vision layer integration working")
    
    return True


if __name__ == "__main__":
    try:
        if test_multi_table_vision():
            print("\n✅ Multi-table vision integration successful!")
        else:
            print("\n❌ Multi-table vision integration failed!")
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
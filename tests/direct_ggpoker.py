#!/usr/bin/env python3

import subprocess
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'vision'))
from screenshot import ScreenCapture
import time


def find_all_ggpoker_windows():
    """Find ALL GGpoker windows and capture each"""
    print("Searching for all GGpoker windows...")
    
    try:
        # AppleScript to find ALL windows
        script = '''
        tell application "System Events"
            set windowList to {}
            try
                tell process "GGnet"
                    repeat with i from 1 to (count of windows)
                        try
                            set win to window i
                            set winPos to position of win
                            set winSize to size of win
                            set x to item 1 of winPos
                            set y to item 2 of winPos
                            set w to item 1 of winSize
                            set h to item 2 of winSize
                            set windowInfo to x & "|" & y & "|" & w & "|" & h & "|GGnet|" & (name of win)
                            set end of windowList to windowInfo
                        end try
                    end repeat
                end tell
            end try
            return windowList
        end tell
        '''
        
        result = subprocess.run(['osascript', '-e', script], 
                              capture_output=True, text=True, timeout=5)
        
        if result.returncode == 0:
            output = result.stdout.strip()
            print(f"AppleScript result: {output}")
            
            # Parse AppleScript list output - better parsing for multiple windows
            if output and output != "{}":
                # Manual parsing - look for complete window patterns
                import re
                pattern = r'(\d+),\s*\|\s*,\s*(\d+),\s*\|\s*,\s*(\d+),\s*\|\s*,\s*(\d+),\s*\|GGnet\|,\s*([^,]+(?:,\s*[^|]+)*)'
                matches = re.findall(pattern, output)
                
                print(f"Debug: Found {len(matches)} complete window patterns")
                
                capture = ScreenCapture()
                debug_path = os.path.join(os.path.dirname(__file__), 'debug')
                os.makedirs(debug_path, exist_ok=True)
                timestamp = int(time.time())
                
                captured_count = 0
                
                for i, match in enumerate(matches):
                    try:
                        x, y, width, height, table_name = match
                        x = int(x)
                        y = int(y)
                        width = int(width)
                        height = int(height)
                        table_name = table_name.strip()
                        
                        print(f"\n✅ Table {i+1}: {table_name}")
                        print(f"   Position: ({x}, {y}) Size: {width}x{height}")
                        
                        # Apply consistent margin adjustment for all windows to avoid decorations
                        # This accounts for title bars, borders, and ensures we capture only app content
                        margin_top = 25    # Title bar
                        margin_sides = 8   # Window borders
                        margin_bottom = 8  # Bottom border
                        
                        adj_x = x + margin_sides
                        adj_y = y + margin_top
                        adj_width = width - (margin_sides * 2)
                        adj_height = height - margin_top - margin_bottom
                        
                        print(f"   📏 Adjusted: ({adj_x}, {adj_y}) Size: {adj_width}x{adj_height}")
                        ggpoker_image = capture.capture_region(adj_x, adj_y, adj_width, adj_height)
                        
                        if ggpoker_image:
                            # Create unique filename from table name
                            table_id = table_name.replace(' ', '_').replace('/', '_').replace('$', '').replace('.', '_')
                            table_id = ''.join(c for c in table_id if c.isalnum() or c in '_-')[:30]
                            
                            filepath = os.path.join(debug_path, f"table_{table_id}_{timestamp}.png")
                            ggpoker_image.save(filepath)
                            print(f"   📸 Saved: {filepath}")
                            
                            captured_count += 1
                        else:
                            print("   ❌ Failed to capture")
                    
                    except ValueError as e:
                        print(f"   Error parsing table {i+1}: {e}")
                        print(f"   Match: {match}")
                
                print(f"\n📊 Found {captured_count} poker tables")
                return captured_count > 0
            else:
                print("   ⚪ No windows found")
        else:
            print(f"   Error: {result.stderr}")
            
    except subprocess.TimeoutExpired:
        print("   ⏰ AppleScript timed out")
    except Exception as e:
        print(f"   Error: {e}")
    
    return False


if __name__ == "__main__":
    if find_all_ggpoker_windows():
        print("✅ Success! GGpoker tables captured.")
    else:
        print("❌ Could not find any GGpoker windows.")
        print("Make sure GGpoker Ontario is running with tables open.")
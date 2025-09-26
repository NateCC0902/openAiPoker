import time
import mss
from PIL import Image
from typing import Optional, Dict, List
import platform
import subprocess
import re
from dataclasses import dataclass


@dataclass
class CaptureRegion:
    """Screen capture region definition."""
    x: int
    y: int
    width: int
    height: int


@dataclass
class GGPokerWindow:
    """GGPoker window information."""
    title: str
    table_id: str
    region: CaptureRegion
    process: str = "GGnet"


class ScreenCapture:
    """Screen capture for poker bot with GGPoker window detection.
    
    Provides clean screen capture functionality plus GGPoker-specific
    multi-table window detection and capture capabilities.
    """
    
    def __init__(self, monitor_index: int = 1):
        """Initialize screen capture.
        
        Args:
            monitor_index: Monitor to capture from (1 = primary display)
        """
        self.sct = mss.mss()
        self.monitor_index = monitor_index
        self._active_region: Optional[CaptureRegion] = None
    
    def capture_full_screen(self) -> Image.Image:
        """Capture the entire screen as RGB PIL Image."""
        monitor = self.sct.monitors[self.monitor_index]
        screenshot = self.sct.grab(monitor)
        return Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
    
    def capture_region(self, region: CaptureRegion) -> Image.Image:
        """Capture a specific screen region as RGB PIL Image."""
        mss_region = {
            "top": region.y,
            "left": region.x, 
            "width": region.width,
            "height": region.height
        }
        screenshot = self.sct.grab(mss_region)
        return Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
    
    def set_active_region(self, region: CaptureRegion) -> None:
        """Set the active capture region for repeated captures."""
        self._active_region = region
    
    def capture_active_region(self) -> Image.Image:
        """Capture the currently set active region.
        
        Returns:
            PIL Image of active region, or full screen if no region set
        """
        if self._active_region is None:
            return self.capture_full_screen()
        return self.capture_region(self._active_region)
    
    def save_image(self, image: Image.Image, filename: Optional[str] = None) -> str:
        """Save a PIL image to disk.
        
        Args:
            image: PIL Image to save
            filename: Output filename, auto-generated if None
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = int(time.time())
            filename = f"capture_{timestamp}.png"
        
        image.save(filename)
        return filename
    
    def find_all_ggpoker_windows(self) -> List[GGPokerWindow]:
        """Find all GGPoker table windows.
        
        Returns:
            List of GGPokerWindow objects for all detected poker tables.
            Excludes lobby windows and system dialogs.
        """
        if platform.system() != "Darwin":
            # Only macOS supported currently
            return []
        
        return self._find_ggpoker_windows_macos()
    
    def capture_all_ggpoker_tables(self, apply_margins: bool = True) -> List[Dict]:
        """Capture all GGPoker table windows.
        
        Args:
            apply_margins: Whether to exclude window decorations (title bar, borders)
            
        Returns:
            List of dicts containing:
            - image: PIL Image of the table
            - table_id: Clean table identifier
            - title: Original window title
            - region: CaptureRegion used
        """
        windows = self.find_all_ggpoker_windows()
        captured_tables = []
        
        for window in windows:
            try:
                # Apply window decoration margins if requested
                capture_region = window.region
                if apply_margins:
                    capture_region = self._apply_window_margins(window.region)
                
                # Capture the table
                table_image = self.capture_region(capture_region)
                
                captured_tables.append({
                    "image": table_image,
                    "table_id": window.table_id,
                    "title": window.title,
                    "region": capture_region
                })
                
            except Exception as e:
                print(f"Error capturing table {window.title}: {e}")
                continue
        
        return captured_tables
    
    def _find_ggpoker_windows_macos(self) -> List[GGPokerWindow]:
        """Find GGPoker windows on macOS using AppleScript."""
        try:
            # AppleScript to find all GGnet process windows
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
                                set windowInfo to x & "|" & y & "|" & w & "|" & h & "|" & (name of win)
                                set end of windowList to windowInfo
                            end try
                        end repeat
                    end tell
                end try
                return windowList
            end tell
            '''
            
            result = subprocess.run(
                ['osascript', '-e', script], 
                capture_output=True, 
                text=True, 
                timeout=5
            )
            
            if result.returncode != 0:
                return []
            
            return self._parse_applescript_output(result.stdout.strip())
            
        except subprocess.TimeoutExpired:
            print("GGPoker window detection timed out")
            return []
        except Exception as e:
            print(f"Error finding GGPoker windows: {e}")
            return []
    
    def _parse_applescript_output(self, output: str) -> List[GGPokerWindow]:
        """Parse AppleScript window list output into GGPokerWindow objects."""
        if not output or output == "{}":
            return []
        
        windows = []
        # Pattern to match: x|y|width|height|window_title
        pattern = r'(\d+),?\s*\|\s*,?\s*(\d+),?\s*\|\s*,?\s*(\d+),?\s*\|\s*,?\s*(\d+),?\s*\|\s*,?\s*([^,}]+(?:[^,}]*)?)'
        matches = re.findall(pattern, output)
        
        for match in matches:
            try:
                x, y, width, height, title = match
                title = title.strip().rstrip(',')
                
                # Skip lobby windows and system dialogs
                if self._is_poker_table_window(title):
                    table_id = self._create_table_id(title)
                    region = CaptureRegion(
                        x=int(x),
                        y=int(y), 
                        width=int(width),
                        height=int(height)
                    )
                    
                    windows.append(GGPokerWindow(
                        title=title,
                        table_id=table_id,
                        region=region
                    ))
                    
            except (ValueError, IndexError):
                continue
        
        return windows
    
    def _is_poker_table_window(self, title: str) -> bool:
        """Check if window title represents a poker table (not lobby/dialog)."""
        title_lower = title.lower()
        
        # Skip known non-table windows
        skip_patterns = [
            "ggpoker.ca",
            "lobby", 
            "cashier",
            "settings",
            "tournament",
            "sit & go"
        ]
        
        for pattern in skip_patterns:
            if pattern in title_lower:
                return False
        
        # Table windows typically contain stake info or table names
        table_indicators = [
            "nlh",     # No Limit Hold'em
            "$",       # Stakes
            "/",       # Stake separator like 0.01/0.02
            "table",   # Explicit table reference
        ]
        
        return any(indicator in title_lower for indicator in table_indicators)
    
    def _create_table_id(self, title: str) -> str:
        """Create a clean table ID from window title."""
        # Remove special characters and normalize
        table_id = title.replace(' ', '_').replace('/', '_').replace('$', '').replace('.', '_')
        table_id = ''.join(c for c in table_id if c.isalnum() or c in '_-')
        return table_id[:50]  # Limit length
    
    def _apply_window_margins(self, region: CaptureRegion) -> CaptureRegion:
        """Apply standard window decoration margins to exclude title bar and borders."""
        # Standard macOS window decorations
        margin_top = 25     # Title bar
        margin_sides = 8    # Left/right borders
        margin_bottom = 8   # Bottom border
        
        return CaptureRegion(
            x=region.x + margin_sides,
            y=region.y + margin_top,
            width=region.width - (margin_sides * 2),
            height=region.height - margin_top - margin_bottom
        )
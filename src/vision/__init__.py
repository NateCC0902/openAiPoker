"""Clean Vision API for Poker Bot.

This module provides a unified, high-level interface for all poker table
vision processing needs.

Primary Classes:
- VisionProcessor: Main class for all vision operations
- VisionConfig: Configuration for vision processing
- ScreenCapture: Direct screen capture functionality

Example Usage:
    # Simple polling loop
    from vision import VisionProcessor
    
    processor = VisionProcessor()
    
    # Every 2 seconds - lightweight turn check
    turn_status = processor.is_my_turn_all_tables()
    
    # When it's your turn - full processing
    for table_id, is_turn in turn_status.items():
        if is_turn:
            result = processor.process_single_table(table_id)
            # Make decision with result.vision_state
"""

from .processor import (
    VisionProcessor,
    VisionConfig, 
    TableProcessingResult,
    TurnCheckResult
)

from .screenshot import (
    ScreenCapture,
    CaptureRegion,
    GGPokerWindow
)


__all__ = [
    # Main API
    "VisionProcessor",
    "VisionConfig",
    "TableProcessingResult", 
    "TurnCheckResult",
    
    # Screen capture
    "ScreenCapture",
    "CaptureRegion",
    "GGPokerWindow",
    
    # HSV utilities
    "pil_to_hsv_opencv",
    "yellow_button_mask",
    "active_ui_mask", 
    "card_face_mask",
    "card_back_mask",
]

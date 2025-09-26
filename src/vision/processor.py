"""Unified Vision Processor for Poker Bot.

This module provides a clean, high-level abstraction for all poker table
vision processing. It orchestrates all individual detectors and handles
configuration, error management, and result aggregation.

Key features:
- Lightweight turn detection for 2s polling loop
- Full vision processing when needed
- Multi-table management
- Error handling and debugging
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from PIL import Image

from .screenshot import ScreenCapture, GGPokerWindow

# Handle relative imports for different execution contexts
try:
    from ..core.state import VisionState, compute_vision_state
except ImportError:
    # Fallback for direct execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))
    from core.state import VisionState, compute_vision_state


logger = logging.getLogger(__name__)


@dataclass
class VisionConfig:
    """Unified configuration for all vision components."""
    
    # Detector config paths (relative to project root)
    button_config_path: Optional[str] = "config/button_detector.json"
    card_config_path: Optional[str] = "config/card_detector.json" 
    turn_config_path: Optional[str] = "config/turn_detector.json"
    player_config_path: Optional[str] = "config/player_info.json"
    
    # Screenshot settings
    monitor_index: int = 1
    apply_window_margins: bool = True
    
    # Debug/logging settings
    save_debug_images: bool = False
    debug_output_dir: Optional[str] = "tests/debug/imgs"
    log_level: str = "INFO"
    
    # Performance settings
    max_tables: int = 8  # Limit simultaneous table processing


@dataclass
class TableProcessingResult:
    """Result of processing a single poker table."""
    
    table_id: str
    window_title: str
    vision_state: VisionState
    processing_time_ms: float
    image_size: tuple[int, int]
    debug_image_path: Optional[str] = None
    errors: List[str] = field(default_factory=list)


@dataclass
class TurnCheckResult:
    """Result of lightweight turn detection."""
    
    table_id: str
    is_my_turn: bool
    confidence: float
    processing_time_ms: float
    error: Optional[str] = None


class VisionProcessor:
    """High-level poker table vision processor.
    
    This class provides a clean abstraction for all poker vision functionality:
    - Lightweight turn detection for efficient polling
    - Multi-table window detection and capture
    - Full vision state computation when needed
    - Error handling and diagnostics
    
    Typical usage for poker bot polling loop:
        processor = VisionProcessor()
        
        # Every 2 seconds - lightweight turn check
        turn_status = processor.is_my_turn_all_tables()
        
        # Only when it's my turn - full processing
        for table_id, is_turn in turn_status.items():
            if is_turn:
                result = processor.process_single_table(table_id)
                # Make decision with result.vision_state
    """
    
    def __init__(self, config: Optional[VisionConfig] = None):
        """Initialize vision processor.
        
        Args:
            config: Vision configuration. Uses defaults if None.
        """
        self.config = config or VisionConfig()
        self._setup_logging()
        
        # Initialize components
        self.screen_capture = ScreenCapture(monitor_index=self.config.monitor_index)
        
        # Preload detector configs for better performance
        self._detector_configs = self._load_detector_configs()
        
        # Cache table windows to avoid repeated AppleScript calls
        self._table_cache: Dict[str, GGPokerWindow] = {}
        self._cache_timestamp = 0
        self._cache_ttl = 30  # Refresh table list every 30 seconds
        
        logger.info(f"VisionProcessor initialized with config: {self.config}")
    
    # ============= LIGHTWEIGHT TURN DETECTION (2s polling) =============
    
    def is_my_turn(self, table_id: str) -> bool:
        """Fast turn detection for a single table.
        
        Args:
            table_id: Table identifier
            
        Returns:
            True if it's currently your turn on this table
        """
        result = self.check_turn(table_id)
        return result.is_my_turn if result else False
    
    def is_my_turn_all_tables(self) -> Dict[str, bool]:
        """Fast turn detection for all active tables.
        
        Returns:
            Dict mapping table_id -> is_my_turn boolean
            
        This is the primary method for the 2-second polling loop.
        """
        results = self.check_turn_all_tables()
        return {r.table_id: r.is_my_turn for r in results if r.error is None}
    
    def check_turn(self, table_id: str) -> Optional[TurnCheckResult]:
        """Lightweight turn detection with full result details.
        
        Args:
            table_id: Table identifier
            
        Returns:
            TurnCheckResult with detection details, or None if table not found
        """
        start_time = time.time()
        
        try:
            # Get table window (from cache if possible)
            window = self._get_table_window(table_id)
            if not window:
                return TurnCheckResult(
                    table_id=table_id,
                    is_my_turn=False,
                    confidence=0.0,
                    processing_time_ms=(time.time() - start_time) * 1000,
                    error=f"Table {table_id} not found"
                )
            
            # Capture just this table
            image = self._capture_table_window(window)
            if not image:
                return TurnCheckResult(
                    table_id=table_id,
                    is_my_turn=False,
                    confidence=0.0,
                    processing_time_ms=(time.time() - start_time) * 1000,
                    error="Failed to capture table image"
                )
            
            # Run only turn detector (lightweight)
            turn_result = self._detect_turn_only(image)
            processing_time = (time.time() - start_time) * 1000
            
            return TurnCheckResult(
                table_id=table_id,
                is_my_turn=turn_result.get("is_my_turn", False),
                confidence=turn_result.get("confidence", 0.0),
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            logger.error(f"Turn check failed for table {table_id}: {e}")
            return TurnCheckResult(
                table_id=table_id,
                is_my_turn=False,
                confidence=0.0,
                processing_time_ms=processing_time,
                error=str(e)
            )
    
    def check_turn_all_tables(self) -> List[TurnCheckResult]:
        """Lightweight turn detection for all active tables.
        
        Returns:
            List of TurnCheckResult for each detected table
        """
        try:
            # Refresh table list if cache is stale
            self._refresh_table_cache_if_needed()
            
            results = []
            for table_id in self._table_cache.keys():
                result = self.check_turn(table_id)
                if result:
                    results.append(result)
            
            logger.debug(f"Checked turn status for {len(results)} tables")
            return results
            
        except Exception as e:
            logger.error(f"Failed to check turn for all tables: {e}")
            return []
    
    # ============= FULL VISION PROCESSING (when turn=True) =============
    
    def process_single_table(self, table_id: str) -> Optional[TableProcessingResult]:
        """Full vision processing for a single table.
        
        Args:
            table_id: Table identifier
            
        Returns:
            Complete processing result with VisionState, or None if failed
            
        Use this when is_my_turn() returns True and you need to make a decision.
        """
        start_time = time.time()
        
        try:
            # Get table window
            window = self._get_table_window(table_id)
            if not window:
                logger.error(f"Table {table_id} not found for processing")
                return None
            
            # Capture table
            image = self._capture_table_window(window)
            if not image:
                logger.error(f"Failed to capture table {table_id}")
                return None
            
            # Full vision processing
            vision_state = compute_vision_state(
                image=image,
                table_id=table_id,
                **self._detector_configs
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            # Save debug image if enabled
            debug_path = None
            if self.config.save_debug_images:
                debug_path = self._save_debug_image(image, table_id)
            
            logger.debug(
                f"Processed table {table_id}: {vision_state.street}, "
                f"turn={vision_state.actions.is_my_turn}, {processing_time:.1f}ms"
            )
            
            return TableProcessingResult(
                table_id=table_id,
                window_title=window.title,
                vision_state=vision_state,
                processing_time_ms=processing_time,
                image_size=image.size,
                debug_image_path=debug_path
            )
            
        except Exception as e:
            logger.error(f"Failed to process table {table_id}: {e}")
            return None
    
    def process_all_tables(self) -> List[TableProcessingResult]:
        """Full vision processing for all detected tables.
        
        Returns:
            List of processing results for each detected table.
            
        Warning: This is expensive. Use is_my_turn_all_tables() first to filter.
        """
        self._refresh_table_cache_if_needed()
        
        results = []
        for table_id in self._table_cache.keys():
            result = self.process_single_table(table_id)
            if result:
                results.append(result)
        
        logger.info(f"Processed {len(results)} tables with full vision")
        return results
    
    def process_single_image(
        self, 
        image: Image.Image, 
        table_id: Optional[str] = None
    ) -> TableProcessingResult:
        """Process a single poker table image (for testing/debugging).
        
        Args:
            image: PIL image of poker table
            table_id: Optional table identifier
            
        Returns:
            Processing result for the image
        """
        start_time = time.time()
        table_id = table_id or "manual_image"
        
        try:
            # Compute vision state
            vision_state = compute_vision_state(
                image=image,
                table_id=table_id,
                **self._detector_configs
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            # Save debug image if enabled
            debug_path = None
            if self.config.save_debug_images:
                debug_path = self._save_debug_image(image, table_id)
            
            return TableProcessingResult(
                table_id=table_id,
                window_title="Manual Image",
                vision_state=vision_state,
                processing_time_ms=processing_time,
                image_size=image.size,
                debug_image_path=debug_path
            )
            
        except Exception as e:
            logger.error(f"Failed to process image: {e}")
            processing_time = (time.time() - start_time) * 1000
            
            # Create empty vision state for error case
            try:
                from ..core.state import _create_empty_vision_state
            except ImportError:
                from core.state import _create_empty_vision_state
            empty_state = _create_empty_vision_state(table_id, str(e))
            
            return TableProcessingResult(
                table_id=table_id,
                window_title="Manual Image",
                vision_state=empty_state,
                processing_time_ms=processing_time,
                image_size=image.size,
                errors=[str(e)]
            )
    
    # ============= TABLE MANAGEMENT =============
    
    def find_tables(self) -> List[GGPokerWindow]:
        """Find all GGPoker table windows.
        
        Returns:
            List of detected GGPoker windows
        """
        return self.screen_capture.find_all_ggpoker_windows()
    
    def refresh_table_list(self) -> Dict[str, GGPokerWindow]:
        """Force refresh of table list and return current tables.
        
        Returns:
            Dict mapping table_id -> GGPokerWindow
        """
        self._refresh_table_cache()
        return self._table_cache.copy()
    
    # ============= PRIVATE METHODS =============
    
    def _get_table_window(self, table_id: str) -> Optional[GGPokerWindow]:
        """Get table window, refreshing cache if needed."""
        self._refresh_table_cache_if_needed()
        return self._table_cache.get(table_id)
    
    def _capture_table_window(self, window: GGPokerWindow) -> Optional[Image.Image]:
        """Capture a single table window."""
        try:
            if self.config.apply_window_margins:
                region = self.screen_capture._apply_window_margins(window.region)
            else:
                region = window.region
            
            return self.screen_capture.capture_region(region)
        except Exception as e:
            logger.error(f"Failed to capture window {window.table_id}: {e}")
            return None
    
    def _detect_turn_only(self, image: Image.Image) -> Dict[str, Any]:
        """Run only turn detection (lightweight)."""
        try:
            from .turn_detector import detect_turn
            turn_cfg = self._detector_configs.get("turn_cfg")
            return detect_turn(image, turn_cfg)
        except Exception as e:
            logger.error(f"Turn detection failed: {e}")
            return {"is_my_turn": False, "confidence": 0.0, "error": str(e)}
    
    def _refresh_table_cache_if_needed(self) -> None:
        """Refresh table cache if it's stale."""
        now = time.time()
        if now - self._cache_timestamp > self._cache_ttl:
            self._refresh_table_cache()
    
    def _refresh_table_cache(self) -> None:
        """Refresh the table cache with current windows."""
        try:
            windows = self.find_tables()
            self._table_cache = {w.table_id: w for w in windows}
            self._cache_timestamp = time.time()
            
            logger.debug(f"Refreshed table cache: {len(self._table_cache)} tables")
        except Exception as e:
            logger.error(f"Failed to refresh table cache: {e}")
    
    def _load_detector_configs(self) -> Dict[str, Any]:
        """Preload all detector configurations."""
        configs = {}
        
        try:
            if self.config.button_config_path:
                from .button_detector import load_button_config
                configs["button_cfg"] = load_button_config(self.config.button_config_path)
        except Exception as e:
            logger.warning(f"Failed to load button config: {e}")
            configs["button_cfg"] = None
        
        try:
            if self.config.card_config_path:
                from .card_detector import load_theme
                configs["card_theme"] = load_theme(self.config.card_config_path)
        except Exception as e:
            logger.warning(f"Failed to load card config: {e}")
            configs["card_theme"] = None
        
        try:
            if self.config.turn_config_path:
                from .turn_detector import load_config
                configs["turn_cfg"] = load_config(self.config.turn_config_path)
        except Exception as e:
            logger.warning(f"Failed to load turn config: {e}")
            configs["turn_cfg"] = None
        
        try:
            if self.config.player_config_path:
                from .player_info import load_player_config
                configs["player_cfg"] = load_player_config(self.config.player_config_path)
        except Exception as e:
            logger.warning(f"Failed to load player config: {e}")
            configs["player_cfg"] = None
        
        return configs
    
    def _save_debug_image(self, image: Image.Image, table_id: str) -> Optional[str]:
        """Save debug image to configured directory."""
        if not self.config.debug_output_dir:
            return None
        
        try:
            debug_dir = Path(self.config.debug_output_dir)
            debug_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = int(time.time())
            filename = f"vision_{table_id}_{timestamp}.png"
            filepath = debug_dir / filename
            
            image.save(filepath)
            logger.debug(f"Saved debug image: {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to save debug image: {e}")
            return None
    
    def _setup_logging(self) -> None:
        """Setup logging for vision processor."""
        level = getattr(logging, self.config.log_level.upper(), logging.INFO)
        logging.basicConfig(
            level=level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
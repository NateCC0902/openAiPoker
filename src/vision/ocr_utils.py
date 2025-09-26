#!/usr/bin/env python3
"""
OCR utilities for extracting text and numbers from poker table images.

This module provides simple, maintainable OCR functionality using PaddleOCR
to convert coordinate-based regions into structured data.
"""

import re
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
from PIL import Image, ImageOps, ImageEnhance
import logging

logger = logging.getLogger(__name__)


class OCREngine:
    """Simple OCR engine wrapper using PaddleOCR."""
    
    def __init__(self):
        """Initialize OCR engine lazily to avoid import errors if not available."""
        self._ocr = None
        self._initialized = False
    
    def _ensure_initialized(self):
        """Initialize PaddleOCR if not already done."""
        if self._initialized:
            return
            
        try:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(
                use_angle_cls=True, 
                lang='en', 
                show_log=False,
                use_gpu=False  # Start with CPU for simplicity
            )
            self._initialized = True
            logger.info("PaddleOCR initialized successfully")
        except ImportError:
            logger.error("PaddleOCR not installed. Install with: pip install paddlepaddle paddleocr")
            self._ocr = None
            self._initialized = True
        except Exception as e:
            logger.error(f"Failed to initialize PaddleOCR: {e}")
            self._ocr = None
            self._initialized = True
    
    def extract_text(self, image: Image.Image, region: Optional[Tuple[int, int, int, int]] = None) -> str:
        """
        Extract text from image or image region with preprocessing for poker cards.
        
        Args:
            image: PIL Image to extract text from
            region: Optional (x, y, width, height) region to crop first
            
        Returns:
            Extracted text string, empty if extraction fails
        """
        self._ensure_initialized()
        
        if not self._ocr:
            logger.warning("OCR not available, returning empty string")
            return ""
        
        try:
            # Crop region if specified
            if region:
                x, y, w, h = region
                image = image.crop((x, y, x + w, y + h))
            
            # Preprocess image for better OCR accuracy on poker cards
            processed_image = self._preprocess_for_ocr(image)
            
            # Convert PIL image to numpy array (required by PaddleOCR)
            img_array = np.array(processed_image)
            
            # Try OCR on preprocessed image first
            results = self._ocr.ocr(img_array, cls=True)
            
            # If preprocessing didn't help, try original image
            if not results or not results[0]:
                img_array = np.array(image)
                results = self._ocr.ocr(img_array, cls=True)
            
            if not results or not results[0]:
                return ""
            
            # Extract text from results
            text_parts = []
            for line in results[0]:
                if line and len(line) >= 2:
                    text_parts.append(line[1][0])
            
            return " ".join(text_parts).strip()
            
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""
    
    def _preprocess_for_ocr(self, image: Image.Image) -> Image.Image:
        """
        Preprocess image for better OCR accuracy on poker cards.
        
        Poker cards often have white text on dark background, but OCR works best
        with dark text on light background.
        """
        try:
            # Convert to grayscale for analysis
            gray = image.convert('L')
            
            # Calculate average brightness
            pixels = np.array(gray)
            avg_brightness = np.mean(pixels)
            
            # If image is dark (white text on dark background), invert it
            if avg_brightness < 127:
                # Invert colors: white text on dark background -> dark text on light background
                gray = ImageOps.invert(gray)
            
            # Enhance contrast
            enhancer = ImageEnhance.Contrast(gray)
            enhanced = enhancer.enhance(2.0)  # Increase contrast
            
            # Convert back to RGB for PaddleOCR
            return enhanced.convert('RGB')
            
        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            return image  # Return original if preprocessing fails


# Global OCR engine instance
_ocr_engine = OCREngine()


def extract_text_from_region(
    image: Image.Image, 
    region: Tuple[int, int, int, int]
) -> Dict[str, Any]:
    """
    Extract text from a specific region of an image.
    
    Args:
        image: PIL Image
        region: (x, y, width, height) region coordinates
        
    Returns:
        Dict with 'text', 'confidence', and 'success' fields
    """
    try:
        text = _ocr_engine.extract_text(image, region)
        return {
            'text': text,
            'confidence': 1.0 if text else 0.0,
            'success': bool(text),
            'region': region
        }
    except Exception as e:
        logger.error(f"Text extraction failed for region {region}: {e}")
        return {
            'text': "",
            'confidence': 0.0,
            'success': False,
            'region': region,
            'error': str(e)
        }


def extract_player_name(
    image: Image.Image, 
    name_region: Tuple[int, int, int, int]
) -> str:
    """
    Extract and clean player name from image region.
    
    Args:
        image: PIL Image of poker table
        name_region: (x, y, width, height) coordinates of name area
        
    Returns:
        Cleaned player name string, empty if no player detected
    """
    # Preprocess: crop, enhance contrast for dark background with dim light text
    try:
        x, y, w, h = name_region
        crop = image.crop((x, y, x + w, y + h))

        proc = _preprocess_dark_bg_text(crop)

        # Upscale slightly to aid OCR on small fonts
        up_w = max(1, int(proc.width * 1.8))
        up_h = max(1, int(proc.height * 1.8))
        proc = proc.resize((up_w, up_h), Image.BILINEAR)

        # Try OCR on preprocessed crop directly
        text = _ocr_engine.extract_text(proc)
        if not text:
            # Fallback to direct region OCR without preprocessing
            text = _ocr_engine.extract_text(image, name_region)
    except Exception as _:
        # Final fallback
        text = _ocr_engine.extract_text(image, name_region)
    
    # Clean up common OCR artifacts for player names
    cleaned = clean_player_name(text)
    
    # Check if this looks like a player name vs. empty seat
    if is_valid_player_name(cleaned):
        return cleaned
    
    return ""


def _preprocess_dark_bg_text(img: Image.Image) -> Image.Image:
    """Enhance dim light text on black background for OCR.

    - Convert to grayscale
    - Apply CLAHE if OpenCV available, else autocontrast
    - Slight brightness/contrast boost
    - Return 3-channel RGB image
    """
    gray = img.convert("L")
    arr = np.array(gray, dtype=np.uint8)
    try:
        import cv2  # type: ignore
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        arr = clahe.apply(arr)
        out = Image.fromarray(arr, mode='L')
    except Exception:
        # Fallback: autocontrast
        out = ImageOps.autocontrast(gray, cutoff=1)

    # Gentle boosts
    out = ImageEnhance.Brightness(out).enhance(1.15)
    out = ImageEnhance.Contrast(out).enhance(1.3)
    return out.convert("RGB")


def clean_player_name(raw_text: str) -> str:
    """
    Clean OCR text to extract valid player name.
    
    Args:
        raw_text: Raw OCR output
        
    Returns:
        Cleaned player name
    """
    if not raw_text:
        return ""
    
    # Remove common OCR artifacts
    text = raw_text.strip()
    
    # Remove common poker UI elements that might be OCR'd
    text = re.sub(r'\$[\d,]+\.?\d*', '', text)  # Remove money amounts
    text = re.sub(r'\b(SIT\s*OUT|AWAY|FOLD|ALL[- ]?IN)\b', '', text, flags=re.IGNORECASE)
    
    # Clean up whitespace and special characters
    text = re.sub(r'[^\w\s-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


def is_valid_player_name(name: str) -> bool:
    """
    Check if extracted text looks like a valid player name.
    
    Args:
        name: Cleaned name string
        
    Returns:
        True if this looks like a player name
    """
    if not name or len(name.strip()) < 2:
        return False
    
    # Common indicators of empty seats or UI elements
    empty_indicators = [
        'empty', 'open', 'seat', 'waiting', 'reserved',
        'join', 'sit', 'play', 'table', 'fold', 'away'
    ]
    
    name_lower = name.lower()
    for indicator in empty_indicators:
        if indicator in name_lower:
            return False
    
    # Must contain at least some letters
    if not re.search(r'[a-zA-Z]', name):
        return False
    
    # Reasonable length check
    if len(name) > 30:  # Probably UI text, not a player name
        return False
    
    return True


def extract_money_amount(
    image: Image.Image, 
    amount_region: Tuple[int, int, int, int]
) -> Optional[float]:
    """
    Extract and parse money amount from image region.
    
    Args:
        image: PIL Image of poker table
        amount_region: (x, y, width, height) coordinates of amount area
        
    Returns:
        Parsed amount as float, None if extraction/parsing fails
    """
    result = extract_text_from_region(image, amount_region)
    
    if not result['success']:
        return None
    
    return parse_money_string(result['text'])


def parse_money_string(text: str) -> Optional[float]:
    """
    Parse money amount from OCR text.
    
    Handles formats like:
    - $1,234.56
    - 1.5K
    - 2.3M  
    - 500
    
    Args:
        text: Raw OCR text containing money amount
        
    Returns:
        Parsed amount as float, None if parsing fails
    """
    if not text:
        return None
    
    # Remove currency symbols and whitespace
    clean_text = re.sub(r'[$¢€£¥]', '', text).strip()
    
    # Handle K/M suffixes
    multiplier = 1.0
    if re.search(r'[KkMm]', clean_text):
        if 'k' in clean_text.lower():
            multiplier = 1000.0
        elif 'm' in clean_text.lower():
            multiplier = 1000000.0
        clean_text = re.sub(r'[KkMm]', '', clean_text)
    
    # Extract number with optional decimal
    number_match = re.search(r'[\d,]+\.?\d*', clean_text)
    if not number_match:
        return None
    
    number_str = number_match.group().replace(',', '')
    
    try:
        amount = float(number_str) * multiplier
        return amount if amount >= 0 else None
    except (ValueError, TypeError):
        return None


def preprocess_hero_card_for_ocr(slot_img: Image.Image) -> List[Tuple[str, Image.Image]]:
    """
    Apply adaptive preprocessing for hero cards based on background color.
    Returns list of (method_name, preprocessed_image) tuples to try.
    """
    preprocessed_images = []
    
    try:
        # Method 1: Gray+Invert 2x (works for black suits like Js)
        gray = slot_img.convert('L')
        pixels = np.array(gray)
        avg_brightness = np.mean(pixels)
        
        if avg_brightness < 127:
            inverted = ImageOps.invert(gray)
            enhanced = ImageEnhance.Contrast(inverted).enhance(2.0)
            scaled = enhanced.resize((enhanced.width * 2, enhanced.height * 2), Image.LANCZOS)
            preprocessed_images.append(("Gray+Invert 2x", scaled.convert('RGB')))
        
        # Method 2: High Contrast 2x (works for blue cards like Kd, 10d)
        high_contrast = ImageEnhance.Contrast(gray).enhance(3.0)
        scaled_contrast = high_contrast.resize((high_contrast.width * 2, high_contrast.height * 2), Image.LANCZOS)
        preprocessed_images.append(("High Contrast 2x", scaled_contrast.convert('RGB')))
        
        # Method 3: Red Channel 2x (works for red suits like 2h)
        rgb_img = slot_img.convert('RGB')
        r, g, b = rgb_img.split()
        
        # Red channel processing
        enhanced_red = ImageEnhance.Contrast(r).enhance(2.5)
        red_pixels = np.array(enhanced_red)
        if np.mean(red_pixels) < 127:
            enhanced_red = ImageOps.invert(enhanced_red)
        scaled_red = enhanced_red.resize((enhanced_red.width * 2, enhanced_red.height * 2), Image.LANCZOS)
        preprocessed_images.append(("Red Channel 2x", scaled_red.convert('RGB')))
        
        # Method 4: Green Channel 2x (for green clubs)
        enhanced_green = ImageEnhance.Contrast(g).enhance(2.5)
        green_pixels = np.array(enhanced_green)
        if np.mean(green_pixels) < 127:
            enhanced_green = ImageOps.invert(enhanced_green)
        scaled_green = enhanced_green.resize((enhanced_green.width * 2, enhanced_green.height * 2), Image.LANCZOS)
        preprocessed_images.append(("Green Channel 2x", scaled_green.convert('RGB')))
        
        # Method 5: Blue Channel 2x (alternative for blue cards)
        enhanced_blue = ImageEnhance.Contrast(b).enhance(2.5)
        blue_pixels = np.array(enhanced_blue)
        if np.mean(blue_pixels) > 127:  # Don't invert for blue channel
            pass
        else:
            enhanced_blue = ImageOps.invert(enhanced_blue)
        scaled_blue = enhanced_blue.resize((enhanced_blue.width * 2, enhanced_blue.height * 2), Image.LANCZOS)
        preprocessed_images.append(("Blue Channel 2x", scaled_blue.convert('RGB')))
        
        # Method 6: Extreme contrast 2x (for challenging green cards like Qc)
        extreme_contrast = ImageEnhance.Contrast(gray).enhance(4.0)
        scaled_extreme = extreme_contrast.resize((extreme_contrast.width * 2, extreme_contrast.height * 2), Image.LANCZOS)
        preprocessed_images.append(("Extreme Contrast 2x", scaled_extreme.convert('RGB')))
        
        # Method 7: J-optimized preprocessing (for thin vertical characters like J)
        j_optimized = ImageEnhance.Sharpness(gray).enhance(3.0)  # Extra sharpness for thin lines
        j_optimized = ImageEnhance.Contrast(j_optimized).enhance(5.0)  # Very high contrast
        j_optimized_scaled = j_optimized.resize((j_optimized.width * 3, j_optimized.height * 3), Image.LANCZOS)  # 3x scaling
        preprocessed_images.append(("J-Optimized 3x", j_optimized_scaled.convert('RGB')))
        
    except Exception as e:
        logger.error(f"Hero card preprocessing failed: {e}")
        # Fallback: return original image scaled 2x
        try:
            scaled_orig = slot_img.resize((slot_img.width * 2, slot_img.height * 2), Image.LANCZOS)
            preprocessed_images.append(("Original 2x", scaled_orig.convert('RGB')))
        except:
            pass
    
    return preprocessed_images


def test_ocr_setup() -> bool:
    """
    Test if OCR is properly set up and working.
    
    Returns:
        True if OCR is working, False otherwise
    """
    try:
        # Create a simple test image with text
        from PIL import Image, ImageDraw, ImageFont
        
        test_img = Image.new('RGB', (200, 50), color='white')
        draw = ImageDraw.Draw(test_img)
        
        try:
            # Try to use a system font
            font = ImageFont.load_default()
        except:
            font = None
            
        draw.text((10, 10), "Test123", fill='black', font=font)
        
        # Try to extract text
        result = _ocr_engine.extract_text(test_img)
        success = 'test' in result.lower() or '123' in result
        
        logger.info(f"OCR test result: '{result}', success: {success}")
        return success
        
    except Exception as e:
        logger.error(f"OCR test failed: {e}")
        return False


if __name__ == "__main__":
    """Simple test when run directly."""
    logging.basicConfig(level=logging.INFO)
    print("Testing OCR setup...")
    
    if test_ocr_setup():
        print("✅ OCR is working!")
    else:
        print("❌ OCR setup failed")
        print("Install dependencies: pip install paddlepaddle paddleocr")

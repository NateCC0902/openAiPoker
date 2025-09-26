Templates for card glyphs (per-theme).

Structure:
- ranks/: 13 images named by rank, e.g., A.png, K.png, Q.png, J.png, T.png, 9.png ... 2.png
- suits/: 4 images named by suit, e.g., h.png (hearts), d.png (diamonds), c.png (clubs), s.png (spades)

Guidelines:
- Crop tightly around the monochrome glyph area; remove background.
- Convert to grayscale; longest side ~16–48 px.
- High contrast, minimal anti-aliasing where possible.

If empty or OpenCV is not installed, detector falls back to face/back presence only.


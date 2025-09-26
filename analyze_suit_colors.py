#!/usr/bin/env python3

"""
Analyze the exact HSV values from suit color samples to calibrate card detection.
"""

from PIL import Image
import numpy as np

def analyze_color_hsv(image_path: str, color_name: str):
    """Analyze HSV values for a color sample image"""
    img = Image.open(image_path).convert('RGB')
    
    # Convert to HSV
    hsv_img = img.convert('HSV')
    hsv_array = np.array(hsv_img)
    
    # Get mean HSV values
    h_mean = np.mean(hsv_array[:, :, 0])
    s_mean = np.mean(hsv_array[:, :, 1]) 
    v_mean = np.mean(hsv_array[:, :, 2])
    
    # Get ranges (min/max)
    h_min, h_max = np.min(hsv_array[:, :, 0]), np.max(hsv_array[:, :, 0])
    s_min, s_max = np.min(hsv_array[:, :, 1]), np.max(hsv_array[:, :, 1])
    v_min, v_max = np.min(hsv_array[:, :, 2]), np.max(hsv_array[:, :, 2])
    
    print(f"\n{color_name.upper()}:")
    print(f"  HSV Mean: H={h_mean:.1f}, S={s_mean:.1f}, V={v_mean:.1f}")
    print(f"  HSV Range: H={h_min}-{h_max}, S={s_min}-{s_max}, V={v_min}-{v_max}")
    
    # Suggest detection ranges (with some tolerance)
    h_range = f"H >= {max(0, h_min-5)} & H <= {min(179, h_max+5)}"
    s_range = f"S >= {max(0, s_min-10)}"
    v_range = f"V >= {max(0, v_min-10)}"
    
    print(f"  Suggested range: ({h_range}) & ({s_range}) & ({v_range})")
    
    return {
        'h_mean': h_mean, 's_mean': s_mean, 'v_mean': v_mean,
        'h_min': h_min, 'h_max': h_max,
        's_min': s_min, 's_max': s_max, 
        'v_min': v_min, 'v_max': v_max
    }

def main():
    print("Analyzing suit colors for card detection...")
    
    # Analyze each suit color
    hearts = analyze_color_hsv("Card H.png", "Hearts (Red)")
    spades = analyze_color_hsv("S card.png", "Spades (Black)")  
    clubs = analyze_color_hsv("card C.png", "Clubs (Green)")
    diamonds = analyze_color_hsv("card D.png", "Diamonds (Blue)")
    table = analyze_color_hsv("table.png", "Table Background")
    
    print("\n" + "="*60)
    print("RECOMMENDED HSV RANGES FOR CARD DETECTION:")
    print("="*60)
    
    print(f"""
def _get_color_masks(hsv: np.ndarray) -> Dict[str, np.ndarray]:
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    
    return {{
        # Hearts (Red) - H={hearts['h_mean']:.0f}, S={hearts['s_mean']:.0f}, V={hearts['v_mean']:.0f}
        'red': (H >= {max(0, hearts['h_min']-5)}) & (H <= {min(179, hearts['h_max']+5)}) & (S >= {max(0, hearts['s_min']-10)}) & (V >= {max(0, hearts['v_min']-10)}),
        
        # Spades (Black) - H={spades['h_mean']:.0f}, S={spades['s_mean']:.0f}, V={spades['v_mean']:.0f}  
        'black': (S <= {spades['s_max']+5}) & (V >= {max(0, spades['v_min']-5)}) & (V <= {spades['v_max']+10}),
        
        # Clubs (Green) - H={clubs['h_mean']:.0f}, S={clubs['s_mean']:.0f}, V={clubs['v_mean']:.0f}
        'green': (H >= {max(0, clubs['h_min']-5)}) & (H <= {min(179, clubs['h_max']+5)}) & (S >= {max(0, clubs['s_min']-10)}) & (V >= {max(0, clubs['v_min']-10)}),
        
        # Diamonds (Blue) - H={diamonds['h_mean']:.0f}, S={diamonds['s_mean']:.0f}, V={diamonds['v_mean']:.0f}
        'blue': (H >= {max(0, diamonds['h_min']-5)}) & (H <= {min(179, diamonds['h_max']+5)}) & (S >= {max(0, diamonds['s_min']-10)}) & (V >= {max(0, diamonds['v_min']-10)})
    }}""")
    
    print(f"\nTable background: H={table['h_mean']:.0f}, S={table['s_mean']:.0f}, V={table['v_mean']:.0f}")

if __name__ == "__main__":
    main()
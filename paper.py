"""Paper background removal shared by data preparation and document writing."""
import numpy as np
from PIL import Image, ImageFilter


def flatten(im):
    """Divide out paper shading, then push near-white to white."""
    g = im.convert('L')
    bg = g.filter(ImageFilter.MaxFilter(21)).filter(ImageFilter.GaussianBlur(12))
    a = np.asarray(g, np.float32) / np.maximum(np.asarray(bg, np.float32), 1)
    a = np.clip((a - 0.12) / (0.90 - 0.12), 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8), 'L')

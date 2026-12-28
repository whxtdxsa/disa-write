"""Ink of a real pen on paper, for PDF pages (user decision of 2026-12-28: like the scanned report of experiment 1).

Measured on the two photographed pages (runs/phys1): stroke centres have .27-.39 of the brightness of the paper (5-95%: .11-.58),
the ink is a blue-black, about .62-.68 pt wide, and gets lighter and darker along a stroke. The old overlay was one flat dark grey.
"""
import io
import numpy as np
from PIL import Image
from scipy import ndimage

INK = np.array([.07, .10, .15])       # darkest ink relative to the paper; a little darker than measured (user decision of 2026-12-28)
PX = 6                                # px per pt in the page


def field(shape, scale, rng):
    """Smooth noise with mean 0 and spread 1; scale in px."""
    h, w = (max(2, int(np.ceil(n / scale)) + 3) for n in shape)
    a = ndimage.zoom(rng.normal(size=(h, w)), scale, order=3)
    y, x = (int(rng.integers(0, max(1, m - n))) for m, n in zip(a.shape, shape))
    a = a[y:y + shape[0], x:x + shape[1]]
    return (a - a.mean()) / max(a.std(), 1e-6)


def png(cover, rng, load=0.):
    """RGBA picture of the ink. cover: 0..1 at PX px per pt; load: this phrase a little darker (+) or lighter (-)."""
    n = .60 * field(cover.shape, 3.2 * PX, rng) + .40 * field(cover.shape, 1.1 * PX, rng) + .30 * rng.normal(size=cover.shape)
    dense = np.clip(1.02 + .10 * n + load, .55, 1)
    a = np.zeros((*cover.shape, 4), np.uint8)
    a[..., :3] = (INK * 255).round()
    a[..., 3] = (255 * np.clip(ndimage.gaussian_filter(cover, .16 * PX), 0, 1) * dense).round()
    buf = io.BytesIO()
    Image.fromarray(a, 'RGBA').save(buf, 'PNG')
    return buf.getvalue()


def from_picture(im, width, height, weight=-.1):
    """Black-on-white model picture -> cover at the page size in pt. weight moves the edge, so strokes get wider (+) or finer (-)."""
    size = max(2, round(width * PX)), max(2, round(height * PX))
    a = 1 - np.asarray(im.convert('L').resize(size, Image.Resampling.BICUBIC), np.float32) / 255
    top = np.percentile(a[a > .2], 80) if (a > .2).any() else 1
    a = a / max(top, .3)
    lab, n = ndimage.label(a > .2, np.ones((3, 3)))              # commas and full stops keep their full size
    if n:
        small = np.r_[False, [max(s[0].stop - s[0].start, s[1].stop - s[1].start) < 4.5 * PX for s in ndimage.find_objects(lab)]]
        a = a + .25 * small[lab]
    return np.clip((a - .42 + weight) / .36 + .5, 0, 1)

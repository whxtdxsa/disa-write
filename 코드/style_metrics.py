"""Measurable handwriting features of one line image, normalised to 64 px ink height."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

NAMES = ('stroke', 'ink', 'slant', 'width', 'pieces', 'grey')


def normal(im):
    a = np.asarray(im.convert('L'))
    r, c = np.where(a < 150)
    im = im.convert('L').crop((c.min(), r.min(), c.max() + 1, r.max() + 1))
    return np.asarray(im.resize((max(8, round(im.width * 64 / im.height)), 64), Image.Resampling.LANCZOS))


def features(im, text):
    a = normal(im)
    ink = a < 128
    n = max(1, len(text.replace(' ', '')))
    # Stroke width: mean distance-to-edge on ridge pixels.
    big = np.asarray(Image.fromarray(a).resize((a.shape[1] * 4, 256), Image.Resampling.BICUBIC)) < 128
    d = ndimage.distance_transform_edt(big)
    ridge = (d == ndimage.maximum_filter(d, 5)) & (d > 1)
    stroke = 2 * d[ridge].mean() / 4
    # Slant: shear that makes vertical strokes line up best (degrees, right-leaning > 0).
    y, x = np.where(ink)
    best = max(range(-10, 46, 2), key=lambda t: np.square(np.bincount(
        (x + y * np.tan(np.radians(t)) + 100).astype(int)).astype(float)).sum())
    pieces = ndimage.label(ink, structure=np.ones((3, 3)))[1] / n
    grey = ((a > 60) & (a < 200)).sum() / max(1, (a < 200).sum())
    return np.array([stroke, ink.mean(), best, a.shape[1] / 64 / n, pieces, grey])


def emptiest(im, width=120):
    """Ink in the emptiest stretch of `width` px (about two syllables), relative to the whole line; near 0 = part is missing."""
    ink = (normal(im) < 150).sum(0).astype(float)
    width = min(width, len(ink))
    return float(np.convolve(ink, np.ones(width) / width, 'valid').min() / ink.mean())


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        folder = Path(folder)
        rows = [json.loads(t) for t in (folder / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]
        rows = [r for r in rows if r.get('source', 'lab').startswith('lab') and len(r['text']) > 8]
        f = np.array([features(Image.open(folder / r['file_name']), r['text']) for r in rows])
        print(folder, len(rows), 'rows')
        for k, name in enumerate(NAMES):
            print(f'   {name:7s} mean {f[:, k].mean():.3f}  sd {f[:, k].std():.3f}')

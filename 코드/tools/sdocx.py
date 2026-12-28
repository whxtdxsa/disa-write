"""Read pen strokes from Samsung Notes .sdocx files (format worked out from the user's own backups).

Each stroke object in a .page file: '$\\0' + 36-char id, 8-byte time, bbox (4 doubles), 5 bytes, 8-byte time, page w/h,
size, ..., point count (u16), first point (2 doubles), then count-1 (dx, dy) pairs of 16-bit
sign-and-magnitude numbers in 1/32 units.
"""
import re, struct, zipfile
from pathlib import Path
import numpy as np

ID = re.compile(rb'\$\x00[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')


def signed(a):
    a = a.astype(np.int32)
    return np.where(a & 0x8000, -(a & 0x7fff), a) / 32


def decode(data, at, nxt, gap):
    """Points if the stroke header is `gap` bytes long and the points fill the stored box, else None."""
    c = at + 8 + gap                       # position of the point count
    if c + 18 > nxt:
        return None
    box = struct.unpack_from('<4d', data, at + 8)
    n = struct.unpack_from('<H', data, c)[0]
    first = struct.unpack_from('<2d', data, c + 2)
    end = c + 18 + 4 * (n - 1)
    if n < 1 or end > nxt or not (box[0] - .1 <= first[0] <= box[2] + .1 and box[1] - .1 <= first[1] <= box[3] + .1):
        return None
    d = np.frombuffer(data, '<u2', 2 * (n - 1), c + 18).reshape(-1, 2)
    pts = np.vstack([[first], first + np.cumsum(signed(d), 0)]) if n > 1 else np.array([first])
    err = np.abs(np.concatenate([pts.min(0), pts.max(0)]) - box).max()
    return (pts, box, float(err), data[end:min(nxt, end + 12 * n + 200)]) if err < .5 else None


def strokes(data):
    """-> list of (points Nx2, bbox, box error, tail bytes), and the number of other objects."""
    marks = [m.end() for m in ID.finditer(data)] + [len(data)]
    out, other = [], 0
    for at, nxt in zip(marks, marks[1:]):
        if at + 60 > len(data):
            continue
        box = struct.unpack_from('<4d', data, at + 8)
        found = None
        if all(0 <= abs(v) < 1e5 for v in box) and box[2] >= box[0] and box[3] >= box[1]:
            for gap in (71, *range(40, 400)):  # 71 in most strokes; moved or pasted ones carry extra fields
                found = decode(data, at, nxt, gap)
                if found:
                    break
        if found:
            out.append(found)
        else:
            other += 1
    return out, other


def pages(path):
    z = zipfile.ZipFile(path)
    for i in z.infolist():
        if i.filename.endswith('.page'):
            yield i.filename, z.read(i)


def pressure(tail, n):
    """First value float32, then count-1 sign-and-magnitude deltas in 1/4096 units."""
    if n < 2 or len(tail) < 4 + 2 * (n - 1):
        return np.full(n, .5)
    first = struct.unpack_from('<f', tail)[0]
    d = signed(np.frombuffer(tail, '<u2', n - 1, 4)) * 32 / 4096
    return np.clip(first + np.concatenate([[0], np.cumsum(d)]), 0, 1)


def draw(items, box, scale, width, pad=10):
    """Render strokes inside box (x0, y0, x1, y1) as black pen on white; width = mean pen width in output px."""
    from PIL import Image, ImageDraw
    k = 4
    x0, y0, x1, y1 = box
    im = Image.new('L', (int((x1 - x0) * scale + 2 * pad) * k, int((y1 - y0) * scale + 2 * pad) * k), 255)
    d = ImageDraw.Draw(im)
    for pts, b, _, tail in items:
        q = ((pts - [x0, y0]) * scale + pad) * k
        p = pressure(tail, len(pts))
        w = width * k * (.6 + .4 * p / max(p.mean(), .02))
        for i in range(len(q)):
            r = w[i] / 2
            d.ellipse((q[i][0] - r, q[i][1] - r, q[i][0] + r, q[i][1] + r), fill=0)
            if i:
                d.line((*q[i - 1], *q[i]), fill=0, width=max(1, round((w[i] + w[i - 1]) / 2)))
    return im.resize((im.width // k, im.height // k), Image.Resampling.LANCZOS)


def lines(items, gap=22):
    """Group strokes into text lines: strokes whose boxes nearly touch sideways. -> list of (box, strokes)."""
    from scipy import ndimage
    items = [t for t in items if t[1][2] - t[1][0] < 60 and t[1][3] - t[1][1] < 45]  # no rules, frames, arrows
    if not items:
        return []
    B = np.array([t[1] for t in items])
    m = np.zeros((int(B[:, 3].max()) + 4, int(B[:, 2].max()) + gap + 4), bool)
    for x0, y0, x1, y1 in B:
        c, h = (y0 + y1) / 2, max(2, (y1 - y0) * .5)
        m[max(0, int(c - h / 2)):int(c + h / 2) + 1, max(0, int(x0)):int(x1) + gap] = True
    lab, _ = ndimage.label(m)
    groups = {}
    for t, (x0, y0, x1, y1) in zip(items, B):
        groups.setdefault(lab[max(0, int((y0 + y1) / 2)), max(0, int((x0 + x1) / 2))], []).append(t)
    boxes = [[np.array([t[1] for t in g]), g] for g in groups.values()]
    out = [((b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()), g) for b, g in boxes]
    main = [o for o in out if o[0][2] - o[0][0] > 60]
    for o in out:                                    # dots and loose strokes join the line they sit in
        if o in main:
            continue
        cx, cy = (o[0][0] + o[0][2]) / 2, (o[0][1] + o[0][3]) / 2
        for k, (b, g) in enumerate(main):
            if b[0] - 8 <= cx <= b[2] + 14 and b[1] - 2 <= cy <= b[3] + 2:
                main[k] = ((min(b[0], o[0][0]), min(b[1], o[0][1]), max(b[2], o[0][2]), max(b[3], o[0][3])), g + o[1])
                break
    return sorted(main, key=lambda o: (o[0][1], o[0][0]))


def render(line, width=2.2):
    """One line at 64 px ink height."""
    b, g = line
    return draw(g, b, 60 / max(b[3] - b[1], 1), width, 4)

if __name__ == '__main__':
    import sys
    for f in sys.argv[1:]:
        good = bad = pts = 0
        pads = []
        for name, data in pages(f):
            s, o = strokes(data)
            good += len(s); bad += o; pts += sum(len(a[0]) for a in s)
            pads += [a[2] for a in s]
        print(Path(f).name, 'strokes', good, 'other objects', bad, 'points', pts,
              'pad pct', np.percentile(pads, [5, 50, 95]).round(2) if pads else '-')

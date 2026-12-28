"""Write answers under the questions of a PDF in the user's handwriting.

  python write_doc.py find  FORM.pdf            -> runs/doc/FORM/job.json + areas_*.png (numbered answer areas)
                                                   + question.md (upload to GPT/Claude with the form and areas_*.png)
  python write_doc.py fill  runs/doc/FORM/job.json ANSWERS.json   -> checks {"area number": "answer"} and stores it
  python write_doc.py write runs/doc/FORM/job.json [candidates]   -> FORM_필기.pdf + final_*.png, review_*.png
  python write_doc.py redo  runs/doc/FORM/job.json 3,7            -> regenerate those review numbers, then write again

The original page is never redrawn: handwriting is laid over it as transparent images.
If an answer does not fit, the page is cut at the question and continues on an extra page.
Everything runs locally, on an NVIDIA GPU or on the CPU (DISA_CPU=1 forces the CPU).
  python write_doc.py check                     -> one test phrase and its speed
"""
import hashlib, json, os, random, re, sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from paper import flatten

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import paths
RUNS = paths.DOCS
CACHE = RUNS / 'cache'
UNIT = 11.1            # pt per Hangul character, measured on 14 real HW8 lines (10.2-12.2)
PITCH, MIN_PITCH = 27, 22  # pt between lines; HW8 uses 23-31
MIN_GAP = 30           # pt of blank height that counts as an answer area
MARGIN = 55
Z = 2                  # detection resolution, pixels per pt
QUESTION = re.compile(r'^\s*(?:문제\s*\d+|Q\s*\d+|\(\d{1,2}\)|\d{1,2}\s*[.)](?!\d)|[①-⑳])')


def units(text):
    return sum(.45 if c == ' ' else .3 if c in '.,·:;' else 1 if '가' <= c <= '힣' else .62 for c in text)


# ---------------------------------------------------------------- finding answer areas
def ink_map(page, dark=120):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(Z, Z), colorspace='gray')
    ink = np.asarray(flatten(Image.frombytes('L', (pix.width, pix.height), pix.samples))) < dark
    lab, n = ndimage.label(ink, structure=np.ones((3, 3)))
    size = np.bincount(lab.ravel())
    keep = size >= 7
    h, w = ink.shape
    edge = 6 * Z
    for i, s in enumerate(ndimage.find_objects(lab), 1):  # scanner edge shadows
        if s[0].stop < edge or s[1].stop < edge or s[0].start > h - edge or s[1].start > w - edge:
            keep[i] = False
    keep[0] = False
    return keep[lab]


def cells(ink, faint):
    """Empty table cells: rectangular blank regions fully enclosed by lines."""
    lab, _ = ndimage.label(~ndimage.binary_dilation(faint, np.ones((3, 3))))
    out = []
    h, w = ink.shape
    for i, s in enumerate(ndimage.find_objects(lab), 1):
        y0, y1, x0, x1 = s[0].start, s[0].stop, s[1].start, s[1].stop
        if x1 - x0 < 24 * Z or y1 - y0 < 14 * Z or (x1 - x0) * (y1 - y0) > .4 * h * w:
            continue
        if (lab[s] == i).mean() > .8 and not ink[y0 + 4:y1 - 4, x0 + 4:x1 - 4].any():
            out.append([v / Z for v in (x0, y0, x1, y1)])
    return out


def text_lines(page):
    out = []
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            t = ''.join(s['text'] for s in l['spans']).strip()
            if t:
                out.append((pymupdf.Rect(l['bbox']), t))
    return sorted(out, key=lambda v: (round(v[0].y0 / 3), v[0].x0))


def find_page(page):
    W, H = page.rect.width, page.rect.height
    ink = ink_map(page)
    areas = [dict(kind='cell', box=b, question='') for b in cells(ink, ink_map(page, 190))]
    body = ink[:int((H - MARGIN + 5) * Z)]
    rows = np.where(body.any(1))[0]
    if not len(rows):
        return areas, 0
    cols = np.where(body.any(0))[0]
    right = max(cols[-1] / Z, W - max(cols[0] / Z, 40))
    lines = text_lines(page)
    # Blank bands: (top of band, bottom of band)
    jumps = np.where(np.diff(rows) > MIN_GAP * Z)[0]
    bands = [(rows[j] / Z, rows[j + 1] / Z) for j in jumps]
    last = rows[-1] / Z
    if H - MARGIN - last > MIN_GAP:
        bands.append((last, H - MARGIN))
    first = rows[0] / Z
    if page.number and first > 45 + 2 * MIN_GAP:  # answer continued from the page before
        areas.append(dict(kind='gap', box=[cols[0] / Z, 45, right, first], question='(앞 쪽에서 이어짐)'))
    prev = 0
    for top, bottom in bands:
        block = body[int(max(prev, top - 80) * Z):int(top * Z) + 1]
        left = np.where(block.any(0))[0][0] / Z
        q = [t for r, t in lines if prev - 2 <= r.y0 and r.y1 <= top + 4]
        q = ' '.join(q[max([i for i, t in enumerate(q) if QUESTION.match(t)], default=0):])
        areas.append(dict(kind='gap', box=[left, top, right, bottom], question=q))
        prev = bottom
    # Numbered questions that are followed directly by the next one: space has to be inserted.
    starts = [i for i, (r, t) in enumerate(lines) if QUESTION.match(t)]
    for a, b in zip(starts, starts[1:]):
        end, nxt = max(r.y1 for r, _ in lines[a:b]), lines[b][0].y0
        table = any(c['kind'] == 'cell' and lines[a][0].y0 < c['box'][1] < nxt for c in areas)
        if end <= nxt + 2 and not table and not any(end - 6 <= t <= nxt + 2 for t, _ in bands):
            areas.append(dict(kind='insert', box=[lines[a][0].x0, (end + nxt) / 2, right, (end + nxt) / 2],
                              question=' '.join(t for _, t in lines[a:b])))
    areas.sort(key=lambda a: (round(a['box'][1] / 8), a['box'][0]))
    return areas, last


ASK = """# 과제 답안 작성 요청

첨부: 과제 PDF, 답란 번호가 표시된 이미지(areas_*.png).
과제를 풀고, 답을 쓸 번호만 골라 아래 형식의 JSON 하나로만 답한다.

    {"3": "첫 문단\\n둘째 문단", "5": "450nm"}

- 손글씨로 옮길 글이므로 LaTeX, 마크다운, 이모지를 쓰지 않는다. 위·아래 첨자는 ₂, ² 같은 문자를 쓴다.
- 문단은 \\n으로만 나눈다. 줄바꿈은 자동이다. 표 칸에는 값만 짧게 쓴다.
- 측정값이나 관찰 결과를 지어내지 않는다. 과제에 없으면 비워 두고 무엇이 필요한지 따로 알린다.
- 답란이 아닌 여백 번호는 넣지 않는다.

## 답란

"""


def room(a):
    x0, y0, x1, y1 = a['box']
    if a['kind'] == 'insert':
        return '길이 제한 없음'
    rows = 1 if a['kind'] == 'cell' else max(1, int((y1 - y0 - 12) / PITCH))
    return f'한글 약 {int((x1 - x0 - 8) / UNIT * rows)}자'


def fill(job_path, answers_path):
    job_path = Path(job_path)
    job = json.loads(job_path.read_text(encoding='utf8'))
    text = Path(answers_path).read_text(encoding='utf-8-sig')
    answers = json.loads(text[text.index('{'):text.rindex('}') + 1])
    ids = {str(a['id']): a for a in job['areas']}
    assert set(answers) <= set(ids), f'unknown area numbers: {sorted(set(answers) - set(ids))}'
    seen = {c for t in (paths.train() / 'metadata.jsonl').read_text(encoding='utf8').splitlines() for c in json.loads(t)['text']}
    for k, a in ids.items():
        a['answer'] = str(answers.get(k, '')).strip()
        if not a['answer']:
            continue
        plan = plan_area(a)
        if a['kind'] == 'gap' and not plan['fits']:
            print(f"area {k}: needs {len(plan['lines'])} lines, more than the space; an extra page will be made")
        if re.search(r'\\[a-zA-Z]+|\$|\*\*|[\U0001F000-\U0001FAFF]', a['answer']):
            print(f'area {k}: contains LaTeX/markdown/emoji, rewrite it as plain text')
        rare = sorted({c for c in a['answer'] if not c.isspace()} - seen)
        if rare:
            print(f"area {k}: not in the training data, check these after writing: {' '.join(rare)}")
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding='utf8')
    print(len(answers), 'answers stored')


def find(pdf):
    pdf = Path(pdf).resolve()
    out = RUNS / pdf.stem
    out.mkdir(parents=True, exist_ok=True)
    job = out / 'job.json'
    old = {}
    if job.exists():  # keep answers already typed
        old = {(a['page'], *[round(v) for v in a['box']]): a['answer'] for a in json.loads(job.read_text(encoding='utf8'))['areas']}
    doc, areas = pymupdf.open(pdf), []
    font = ImageFont.truetype(r'C:\Windows\Fonts\malgunbd.ttf', 18)
    for p, page in enumerate(doc):
        found, _ = find_page(page)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5))
        im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
        d = ImageDraw.Draw(im)
        for a in found:
            n = len(areas) + 1
            box = [round(float(v), 1) for v in a['box']]
            areas.append(dict(id=n, page=p + 1, kind=a['kind'], box=box, question=a['question'],
                              answer=old.get((p + 1, *[round(v) for v in box]), '')))
            color = dict(gap=(0, 90, 220), cell=(0, 140, 60), insert=(210, 60, 0))[a['kind']]
            x0, y0, x1, y1 = [v * 1.5 for v in box]
            d.rectangle((x0, y0 + 2, x1, max(y1 - 2, y0 + 4)), outline=color, width=2)
            d.text((x0 + 4, y0 + 2), str(n), font=font, fill=color)
        im.save(out / f'areas_{p + 1}.png')
    job.write_text(json.dumps(dict(pdf=str(pdf), areas=areas), ensure_ascii=False, indent=1), encoding='utf8')
    (out / 'question.md').write_text(ASK + ''.join(
        f"- {a['id']}번 ({a['page']}쪽, {dict(gap='답란', cell='표 칸', insert='자리 없음, 자동으로 늘어남')[a['kind']]}, "
        f"{room(a)}) {a['question']}\n" for a in areas), encoding='utf8')
    print(f'{len(areas)} areas on {len(doc)} pages ->', job)
    for a in areas:
        print(a['id'], f"p{a['page']}", a['kind'], a['box'], a['question'][:60])


# ---------------------------------------------------------------- text -> lines -> images
def wrap(text, width):
    lines = []
    for para in text.split('\n'):
        cur = ''
        for word in para.split():
            if cur and units(cur + ' ' + word) * UNIT > width:
                lines.append(cur)
                cur = word
            else:
                cur = (cur + ' ' + word).strip()
        if cur:
            lines.append(cur)
    return lines


def chunks(line, limit=27):
    """Split long lines near the middle: short pieces have fewer broken characters."""
    if len(line) <= limit or ' ' not in line:
        return [line]
    mid = min((i for i, c in enumerate(line) if c == ' '), key=lambda i: abs(i - len(line) / 2))
    return chunks(line[:mid], limit) + chunks(line[mid + 1:], limit)


def cache_file(text):
    return CACHE / (hashlib.sha1(('ref|1.0|1.3|' + text).encode()).hexdigest()[:16] + '.png')


def generate(texts, count, redo=()):
    todo = [t for t in dict.fromkeys(texts) if t in redo or not cache_file(t).exists()]
    if not todo:
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    import time
    import write_line as w
    from safetensors.torch import load_file
    w.s.m.vae.load_state_dict(load_file(str(w.s.OUT / 'vae_user.safetensors')))
    w.s.set_adapter(w.s.OUT / 'ref.safetensors')
    from tune_style import candidates as ranked
    usual = w.REFS
    spare = [i for _, i, t in ranked() if i not in usual and '₂' not in t][:15]
    for n, t in enumerate(todo, 1):
        start = time.time()
        tries = 0
        if t in redo:  # other reference lines, and legibility before style; the old image is kept as .N.png
            old = json.loads(cache_file(t).with_suffix('.json').read_text(encoding='utf8'))
            tries = old.get('tries', 0) + 1
            cache_file(t).replace(cache_file(t).with_suffix(f'.{tries}.png'))
            k = (tries - 1) % 3 * 5
            w.REFS = spare[k:k + 5]
            best = min(w.whole(w.candidates(t, 1.0)), key=lambda c: c['text'])
        else:
            w.REFS = usual[:count]
            best = w.choose(w.candidates(t, 1.0))
        best['image'].save(cache_file(t))
        cache_file(t).with_suffix('.json').write_text(json.dumps(
            dict(text=t, tries=tries, ref=best['ref'], match=round(best['text'], 3), style=round(best['style'], 2)), ensure_ascii=False), encoding='utf8')
        print(f'{n}/{len(todo)} {time.time() - start:.0f}s match {best["text"]:.3f}', t, flush=True)


def check(text='용액의 온도를 측정하였다.', out='check.png'):
    """One phrase with one reference line: shows that this PC can write, and how fast."""
    out = Path(out).resolve()
    import time
    import write_line as w
    from safetensors.torch import load_file
    w.s.m.vae.load_state_dict(load_file(str(w.s.OUT / 'vae_user.safetensors')))
    w.s.set_adapter(w.s.OUT / 'ref.safetensors')
    w.REFS = w.REFS[:1]
    start = time.time()
    best = w.candidates(text, 1.0)[0]
    best['image'].save(out)
    print(f"{w.s.dev}: {time.time() - start:.1f}s per image, match {best['text']:.3f}, saved {out}")


def clean(im):
    """Drop the isolated dot at the left end and crop to ink."""
    a = np.asarray(im.convert('L')).copy()
    lab, _ = ndimage.label(a < 170, structure=np.ones((3, 3)))
    objs = ndimage.find_objects(lab)
    if len(objs) > 1:
        first = min(range(len(objs)), key=lambda i: objs[i][1].start)
        s = objs[first]
        rest = min(o[1].start for i, o in enumerate(objs) if i != first)
        if s[0].stop - s[0].start < 9 and s[1].stop - s[1].start < 9 and rest >= s[1].stop - 1:
            a[max(0, s[0].start - 2):s[0].stop + 2, :s[1].stop + 1] = 255
    r, c = np.where(a < 170)
    if not len(r):
        return Image.new('L', (8, 8), 255)
    return Image.fromarray(a[r.min():r.max() + 1, c.min():c.max() + 1])


def loosen(im, rng):
    """Small word-by-word changes of height, size and spacing; generated lines are too even."""
    a = np.asarray(im)
    blank = ~(a < 200).any(0)
    lab, _ = ndimage.label(blank)
    gaps = [s[0] for s in ndimage.find_objects(lab) if s[0].stop - s[0].start >= 9]
    edges = [0] + [(g.start + g.stop) // 2 for g in gaps] + [a.shape[1]]
    out = Image.new('L', (int(a.shape[1] * 1.1) + 20, a.shape[0] + 16), 255)
    x, y = 0, 0.
    for x0, x1 in zip(edges, edges[1:]):
        k = rng.uniform(.95, 1.05)
        y = .5 * y + rng.uniform(-2.2, 2.2)
        part = Image.fromarray(a[:, x0:x1])
        part = part.resize((max(1, round(part.width * k)), max(1, round(part.height * k))), Image.Resampling.BICUBIC)
        top = round(8 + y + a.shape[0] * (1 - k) / 2)
        out.paste(part, (x, max(0, top)))
        x += part.width + round(rng.uniform(-2, 3))
    return clean(out)


def overlay(im):
    a = np.clip((255 - np.asarray(im, np.float32)) * 1.4, 0, 255).astype(np.uint8)
    rgba = np.zeros((*a.shape, 4), np.uint8)
    rgba[..., :3] = (38, 38, 44)
    rgba[..., 3] = a
    import io
    buf = io.BytesIO()
    Image.fromarray(rgba, 'RGBA').save(buf, 'PNG')
    return buf.getvalue()


def draw_line(page, line, x, centre, scale, rng):
    """Put one line of handwriting with its ink centre at `centre`."""
    for part in chunks(line):
        im = loosen(clean(Image.open(cache_file(part))), rng)
        w = units(part) * UNIT * scale * rng.uniform(.98, 1.02)
        k = min(w / im.width, 21 * scale / im.height)
        a = 255 - np.asarray(im, np.float32)
        mass = float((a.sum(1) * np.arange(len(a))).sum() / a.sum())
        y0 = centre - mass * k + rng.uniform(-.5, .5)
        page.insert_image(pymupdf.Rect(x, y0, x + im.width * k, y0 + im.height * k), stream=overlay(im), keep_proportion=False)
        x += im.width * k + .5 * UNIT * scale * rng.uniform(.85, 1.3)


def plan_area(a):
    x0, y0, x1, y1 = a['box']
    if a['kind'] == 'cell':
        line = ' '.join(a['answer'].split())
        scale = min(1, (x1 - x0 - 6) / (units(line) * UNIT * 1.05), (y1 - y0 - 2) / 20)
        if scale < .55:
            print(f"warning: area {a['id']} is too small for its answer (scale {scale:.2f})")
        return dict(a, lines=[line], scale=scale, need=0)
    lines = wrap(a['answer'], (x1 - x0 - 8) * .97)
    pitch = min(PITCH, (y1 - y0 - 12) / max(1, len(lines)))
    fits = pitch >= MIN_PITCH
    pitch = pitch if fits else PITCH - 2
    return dict(a, lines=lines, scale=1, pitch=pitch, fits=fits, need=pitch * len(lines) + 14)


def write(job_path, count=5, redo=(), hand=None):
    """hand: other handwriting with hand.line(page, line, x, centre, scale); then only the pages are made (손글씨변환)."""
    line_ = (lambda page, line, x, centre, scale, rng: hand.line(page, line, x, centre, scale)) if hand else draw_line
    job_path = Path(job_path).resolve()
    job = json.loads(job_path.read_text(encoding='utf8'))
    todo = [plan_area(a) for a in job['areas'] if a['answer'].strip()]
    assert todo, 'no answers in job.json'
    if not hand:
        texts = [c for a in todo for l in a['lines'] for c in chunks(l)]
        generate(texts, count, {texts[i - 1] for i in redo})
    src, out = pymupdf.open(job['pdf']), pymupdf.open()
    rng = random.Random(3)

    def put(page, a, dy=0., first=0, last=None):
        x0, y0, x1, y1 = a['box']
        if a['kind'] == 'cell':
            w = units(a['lines'][0]) * UNIT * a['scale']
            line_(page, a['lines'][0], (x0 + x1 - w) / 2, (y0 + y1) / 2 + dy, a['scale'], rng)
            return
        for n, line in enumerate(a['lines'][first:last]):
            line_(page, line, x0 + rng.uniform(1, 7), y0 + dy + 8 + a['pitch'] * (n + .5), 1, rng)

    for p in range(len(src)):
        here = [a for a in todo if a['page'] == p + 1]
        W, H = src[p].rect.width, src[p].rect.height
        if all(a['kind'] == 'cell' or a['fits'] for a in here):
            out.insert_pdf(src, from_page=p, to_page=p)
            for a in here:
                put(out[-1], a)
            continue
        # Reflow: copy the page in slices and open up space below each question.
        limit = H - MARGIN
        _, content_end = find_page(src[p])
        page = out.new_page(width=W, height=H)
        page.show_pdf_page(pymupdf.Rect(0, limit, W, H), src, p, clip=pymupdf.Rect(0, limit, W, H))
        y = pos = 0.

        def slice_to(end):
            nonlocal page, y, pos
            h = end - pos
            if h <= 0:
                return
            if y + h > limit + 1 and y > 0:
                page, y = out.new_page(width=W, height=H), 45.
            page.show_pdf_page(pymupdf.Rect(0, y, W, y + h), src, p, clip=pymupdf.Rect(0, pos, W, end))
            for c in here:
                if c['kind'] == 'cell' and pos <= c['box'][1] < end:
                    put(page, c, y - pos)
            y += h
            pos = end

        for a in sorted((a for a in here if a['kind'] != 'cell'), key=lambda a: a['box'][1]):
            top, bottom = a['box'][1], a['box'][3]
            slice_to(top + (1 if a['kind'] == 'gap' else 0))
            done = 0
            while done < len(a['lines']):
                room = int((limit - y - 10) // a['pitch'])
                if room < 1:
                    page, y = out.new_page(width=W, height=H), 45.
                    continue
                n = min(room, len(a['lines']) - done)
                put(page, a, y - top, done, done + n)
                done += n
                y += n * a['pitch'] + 14
            pos = max(pos, min(bottom, content_end) - 3 if a['kind'] == 'gap' else top)
        slice_to(content_end + 3)
    pdf = job_path.parent / f"{Path(job['pdf']).stem}_필기.pdf"
    out.save(pdf, garbage=4, deflate=True)
    if not hand:
        review(job_path.parent, texts)
    for old in job_path.parent.glob('final_*.png'):
        old.unlink()
    for n, page in enumerate(pymupdf.open(pdf), 1):
        page.get_pixmap(dpi=130).save(job_path.parent / f'final_{n}.png')
    print(len(src), '->', len(out), 'pages', pdf)


def review(folder, texts):
    font = ImageFont.truetype(r'C:\Windows\Fonts\malgun.ttf', 15)
    for old in folder.glob('review_*.png'):
        old.unlink()
    for s in range(0, len(texts), 18):
        part = texts[s:s + 18]
        sheet = Image.new('RGB', (820, 72 * len(part)), 'white')
        d = ImageDraw.Draw(sheet)
        for n, t in enumerate(part):
            meta = json.loads(cache_file(t).with_suffix('.json').read_text(encoding='utf8'))
            d.text((4, n * 72 + 2), f'{s + n + 1}  {t}   ({meta["match"]})', font=font, fill=(0, 60, 180))
            im = clean(Image.open(cache_file(t)))
            k = min(44 / im.height, 780 / im.width)
            sheet.paste(im.resize((max(1, int(im.width * k)), int(im.height * k)), Image.Resampling.LANCZOS), (30, n * 72 + 24))
        sheet.save(folder / f'review_{s // 18 + 1}.png')


if __name__ == '__main__':
    if sys.argv[1] == 'find':
        find(sys.argv[2])
    elif sys.argv[1] == 'check':
        RUNS.mkdir(parents=True, exist_ok=True)
        check(out=RUNS / 'check.png')
    elif sys.argv[1] == 'fill':
        fill(*sys.argv[2:4])
    elif sys.argv[1] == 'write':
        write(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    elif sys.argv[1] == 'redo':
        write(sys.argv[2], redo=[int(x) for x in sys.argv[3].split(',')])
    else:
        sys.exit(__doc__)

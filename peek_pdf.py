"""Print the image layers of selected PDFs and save small page previews."""
import sys
from pathlib import Path
import pymupdf as fitz

root = Path(__file__).resolve().parent
src = root / '원본데이터'
out = root / 'runs/study/peek'
out.mkdir(parents=True, exist_ok=True)
for spec in sys.argv[1:]:
    key, pages = spec.split('@')
    path = next(p for p in sorted(src.rglob('*.pdf')) if key in p.name)
    doc = fitz.open(path)
    for i in map(int, pages.split(',')):
        page = doc[i]
        print(path.name, 'page', i, 'size', [round(v) for v in page.rect.br])
        for im in page.get_images(full=True):
            xref, smask, w, h, bpc, cs, _, name, flt = im[:9]
            box = [tuple(round(v) for v in r) for r in page.get_image_rects(xref)]
            print('   xref', xref, 'smask', smask, f'{w}x{h}', cs, flt, box)
        page.get_pixmap(dpi=110).save(out / f'{key}_{i}.png')

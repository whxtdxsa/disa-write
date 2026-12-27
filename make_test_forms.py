"""Two blank forms for testing write_doc.py.

scan_form.pdf : HW8 pages 4-6 as a scan with the handwriting erased (page 4: only the answers to 4 and 5)
text_form.pdf : digital form with a table, answer space, and two questions without any space between them
"""
from pathlib import Path
import io
import numpy as np
import pymupdf
from PIL import Image, ImageFilter

root = Path(__file__).resolve().parent
out = root / 'runs/doc/forms'
out.mkdir(parents=True, exist_ok=True)

ERASE = {  # 917 px wide preview coordinates
    3: [(125, 632, 870, 825), (120, 1072, 900, 1290), (260, 240, 330, 275), (630, 236, 700, 272)],
    4: [(140, 412, 790, 545)],
    5: [(120, 80, 780, 205), (145, 510, 760, 612)],
}
src = pymupdf.open(next((root / '원본데이터').rglob('일반화학및실험2_HW8_2022*.pdf')))
doc = pymupdf.open()
for p, boxes in ERASE.items():
    z = 1834 / src[p].rect.width
    pix = src[p].get_pixmap(matrix=pymupdf.Matrix(z, z))
    im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
    small = im.resize((im.width // 4, im.height // 4))
    paper = small.filter(ImageFilter.MaxFilter(21)).filter(ImageFilter.GaussianBlur(10)).resize(im.size)
    noise = np.random.default_rng(p).normal(-3, 1.5, (im.height, im.width, 1))
    paper = Image.fromarray(np.clip(np.asarray(paper, np.float32) + noise, 0, 255).astype(np.uint8))
    for b in boxes:
        b = tuple(v * 2 for v in b)
        im.paste(paper.crop(b), b[:2])
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=90)
    doc.new_page(width=src[p].rect.width, height=src[p].rect.height).insert_image(src[p].rect, stream=buf.getvalue())
doc.save(out / 'scan_form.pdf')

doc = pymupdf.open()
page = doc.new_page(width=595, height=842)
page.insert_font(fontname='kr', fontfile=r'C:\Windows\Fonts\malgun.ttf')
say = lambda y, t, x=60, size=11: page.insert_text((x, y), t, fontname='kr', fontsize=size)
say(70, '산화 환원 실험 결과 보고서', size=16)
say(110, '1. 측정한 값을 표에 적으시오.')
xs, ys = [60, 180, 300, 420, 535], [125, 155, 190]
for x in xs:
    page.draw_line((x, ys[0]), (x, ys[-1]))
for y in ys:
    page.draw_line((xs[0], y), (xs[-1], y))
for x, t in zip(xs, ['시료', '파장', '흡광도', '색']):
    say(145, t, x + 40)
say(225, '2. 반응 속도가 온도에 따라 달라지는 이유를 설명하시오.')
say(400, '3. 실험에서 생길 수 있는 오차의 원인을 쓰시오.')
say(420, '4. 오차를 줄이는 방법을 쓰시오.')
say(440, '5. 이 실험으로 알 수 있는 점을 정리하시오.')
say(815, '- 1 -', 285, 9)
doc.save(out / 'text_form.pdf')
print('forms ready')

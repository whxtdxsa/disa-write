"""Contact sheets of line images with their labels, for checking transcriptions by eye."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'dataset_v1/train'
out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'runs/study/labels'
out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(t) for t in (folder / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]
font = ImageFont.truetype(r'C:\Windows\Fonts\malgun.ttf', 17)
PER, W, H = 20, 1150, 76
for s in range(0, len(rows), PER):
    part = rows[s:s + PER]
    sheet = Image.new('RGB', (W, H * len(part)), 'white')
    d = ImageDraw.Draw(sheet)
    for n, r in enumerate(part):
        im = Image.open(folder / r['file_name']).convert('RGB')
        k = min(48 / im.height, (W - 10) / im.width)
        im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.Resampling.LANCZOS)
        y = n * H
        sheet.paste(im, (5, y + 24))
        d.text((5, y), r['file_name'][5:9] + '  ' + r['text'], font=font, fill=(0, 60, 180))
        d.line([(0, y + H - 1), (W, y + H - 1)], fill=(200, 200, 200))
    sheet.save(out / f'sheet_{s // PER:02d}.png')
print(len(rows), 'rows')

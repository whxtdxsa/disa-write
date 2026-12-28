"""Korean font for comparison sheets on Windows and Linux. DISA_FONT=/path/to/font overrides the search."""
import os
from pathlib import Path
from PIL import ImageFont

PLACES = [r'C:\Windows\Fonts\malgun.ttf', '~/.fonts', '~/.local/share/fonts', '/usr/share/fonts', '/usr/local/share/fonts']
NAMES = ['NanumGothic.ttf', 'NotoSansCJK-Regular.ttc', 'NotoSansKR-Regular.*', 'NotoSansCJKkr-Regular.otf', 'UnDotum.ttf']


def find():
    if os.environ.get('DISA_FONT'):
        return os.environ['DISA_FONT']
    for place in (Path(p).expanduser() for p in PLACES):
        if place.is_file():
            return str(place)
        for name in NAMES:
            for hit in place.rglob(name):
                return str(hit)


def font(size):
    path = find()
    if path:
        return ImageFont.truetype(path, size)
    print('No Korean font found: sheet titles will not be readable. Put NanumGothic.ttf in ~/.fonts or set DISA_FONT.')
    return ImageFont.load_default(size)

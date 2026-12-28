"""Everything needed on another PC that is not in git: trained models, handwriting data, phrase bank, settings. Keep it private.

  python 코드/개인자료.py 묶기 [폴더]     -> 손글씨_개인자료.zip (default: the project folder)
  python 코드/개인자료.py 풀기 FILE.zip   existing files are kept
"""
import json, sys, zipfile
from pathlib import Path

top = Path(__file__).resolve().parent.parent
ROOTS = ('모델', '데이터', '손글씨변환', '문서')


def files():
    m = json.loads((top / '모델/목록.json').read_text(encoding='utf8'))
    now = m['지금']
    names = {now, *m['모델'][now]['섞음'], 'vae_user', 'ref_v5'}
    out = [top / '모델/목록.json', top / '손글씨변환/설정.json', top / '모델/기본/reference.png', *(top / f'모델/{n}.safetensors' for n in sorted(names))]
    for d in ('데이터', '모델/비교/real', '손글씨변환/저장고', '문서'):
        out += sorted(p for p in (top / d).rglob('*') if p.is_file())
    return out


def pack(folder):
    path = Path(folder) / '손글씨_개인자료.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:
        for p in files():
            z.write(p, p.relative_to(top).as_posix())
    print(f'{path}\n파일 {len(files())}개, {path.stat().st_size >> 20} MB. 필체를 흉내 낼 수 있는 자료이니 공개된 곳에 올리지 않습니다.')


def unpack(path):
    new = kept = 0
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            p = (top / i.filename).resolve()
            if top not in p.parents or i.filename.split('/')[0] not in ROOTS:
                sys.exit(f'묶음에 있으면 안 되는 파일입니다: {i.filename}')
            if p.exists():
                kept += 1
                continue
            z.extract(i, top)
            new += 1
    print(f'새로 푼 파일 {new}개, 이미 있어 그대로 둔 파일 {kept}개')


if __name__ == '__main__':
    if sys.argv[1:2] == ['묶기']:
        pack(sys.argv[2] if len(sys.argv) > 2 else top)
    elif sys.argv[1:2] == ['풀기'] and len(sys.argv) == 3:
        unpack(sys.argv[2])
    else:
        sys.exit(__doc__)

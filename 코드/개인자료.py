"""개인 자료를 새 PC로 옮깁니다. 신뢰하는 본인 백업만 사용하세요.
  python 코드/개인자료.py 묶기 [새폴더]
  python 코드/개인자료.py 풀기 손글씨_개인자료.zip
  python 코드/개인자료.py 확인
  python 코드/개인자료.py 백업|목록|미리보기|복원 폴더
  python 코드/개인자료.py 점검 [--서버]
"""
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path, PureWindowsPath
import paths

INDEX = paths.MODELS / '목록.json'
REFERENCE = paths.BASE / 'reference.png'
FIXED = (INDEX, paths.SETTINGS, REFERENCE)
SKIP = {'.pyc', '.pem', '.key', '.ppk', '.part', '.lock'}


def allowed(p):
    if p in FIXED or (p.parent == paths.MODELS and p.suffix == '.safetensors'):
        return True
    return (any(d in p.parents for d in paths.PRIVATE_DIRS)
            and '__pycache__' not in p.parts and '.ssh' not in p.parts
            and p.suffix.lower() not in SKIP and not p.name.startswith(('id_rsa', 'id_ed25519', '.env')))


def check():
    m = json.loads(INDEX.read_text(encoding='utf8'))
    now = m['지금']
    if paths.private('모델') != now:
        sys.exit('설정과 모델 목록의 기본 모델이 다릅니다.')
    names = {now, *m['모델'][now]['섞음'], 'vae_user', 'ref_v5'}
    train = paths.train()
    rows = (train / 'metadata.jsonl').read_text(encoding='utf8').splitlines()
    if not rows or not names:
        sys.exit('학습 자료가 비어 있습니다.')
    required = [*FIXED, *(paths.MODELS / (n + '.safetensors') for n in names),
                paths.GLYPHS / 'glyphs.pkl', paths.GLYPHS / 'glyphs2.pkl', paths.GLYPHS / '종이.jpeg',
                paths.PHYS / 'refs.json', paths.TESTS / 'real/feat.npz', paths.TESTS / 'real/read.json']
    for d in (train, paths.PHYS, paths.HW8):
        for line in (d / 'metadata.jsonl').read_text(encoding='utf8').splitlines():
            required.append(d / json.loads(line)['file_name'])
    for p in required:
        if not p.is_file() or not p.stat().st_size:
            sys.exit(f'필수 파일 누락: {p}')
    print(f'개인 자료 확인 완료. 기본 모델 {now}, 학습 자료 {len(rows)}줄')
    if not Path(paths.private('서버')['키']).expanduser().is_file():
        print('이 PC의 SSH 키 위치를 설정하세요. 개인 키는 백업에 넣지 않습니다.')


def files():
    key = Path(paths.private('서버')['키']).expanduser().resolve()
    yield from FIXED
    yield from sorted(paths.MODELS.glob('*.safetensors'))
    for d in paths.PRIVATE_DIRS:
        for p in sorted(d.rglob('*')):
            if p.is_file() and allowed(p) and p != key:
                yield p


def pack(folder):
    check()
    folder = Path(folder).resolve()
    if any(folder == d or d in folder.parents for d in paths.PRIVATE_DIRS):
        sys.exit('백업 대상 밖의 폴더를 지정하세요.')
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / paths.BACKUP_ZIP
    if target.exists():
        sys.exit('같은 이름의 백업이 있습니다. 새 폴더를 지정하세요.')
    partial = target.with_suffix('.zip.part')
    parents = set()
    with zipfile.ZipFile(partial, 'x') as z:
        for p in files():
            if p.parent not in parents:
                if p.parent.resolve() != p.parent:
                    sys.exit(f'링크된 폴더: {p.parent}')
                parents.add(p.parent)
            if p.is_symlink() or not p.is_file():
                sys.exit(f'링크 또는 누락된 파일: {p}')
            z.write(p, p.relative_to(paths.top).as_posix())
    with zipfile.ZipFile(partial) as z:
        bad = z.testzip()
        if bad:
            sys.exit(f'백업 검증 실패: {bad}')
        count = len(z.infolist())
    partial.rename(target)
    print(f'{target}\n{count}개, {target.stat().st_size >> 20} MiB. 암호화되지 않은 개인 자료입니다.')


def unpack(path):
    # Validate the entire archive and detect stale files before making any changes.
    pending, seen, parents = [], set(), set()
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            name = i.filename
            p = paths.top / name
            if (i.is_dir() or ':' in name or '\\' in name or
                    any(part in ('', '.', '..') or part.endswith((' ', '.')) or PureWindowsPath(part).is_reserved()
                    for part in name.split('/')) or paths.top not in p.parents
                    or not allowed(p) or name.casefold() in seen):
                sys.exit(f'허용되지 않은 파일: {name}')
            seen.add(name.casefold())
            if p.parent not in parents:
                if p.parent.resolve() != p.parent:
                    sys.exit(f'링크된 폴더: {p.parent}')
                parents.add(p.parent)
            if p.is_symlink():
                sys.exit(f'링크된 파일: {name}')
            if not p.exists():
                pending.append((i, p))
                continue
            with p.open('rb') as existing, z.open(i) as incoming:
                if hashlib.file_digest(existing, 'sha256').digest() != hashlib.file_digest(incoming, 'sha256').digest():
                    sys.exit(f'기존 파일과 다릅니다: {name}. 새로 받은 저장소에 복원하세요.')
        if not all(p.relative_to(paths.top).as_posix().casefold() in seen for p in FIXED):
            sys.exit('개인 자료 묶음에 필수 파일이 없습니다.')
        if z.testzip():
            sys.exit('손상된 백업입니다.')
        for i, p in pending:
            p.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, p.open('xb') as dst:
                shutil.copyfileobj(src, dst)
    print(f'복원 {len(pending)}개, 동일한 파일 {len(seen)-len(pending)}개')
    check()


def main(args):
    if os.getenv('DISA_DATA'):
        sys.exit('이전 데이터 선택을 해제하고 실행하세요.')
    if args == ['확인']:
        check()
    elif args[:1] == ['묶기'] and len(args) <= 2:
        pack(args[1] if len(args) == 2 else paths.top)
    elif args[:1] == ['풀기'] and len(args) == 2:
        unpack(args[1])
    elif args in (['점검'], ['점검','--서버']):
        from 환경점검 import diagnose
        diagnose(len(args) == 2)
    elif len(args) == 2 and args[0] in ('백업', '목록', '미리보기', '복원'):
        from 백업관리 import run
        run(args[0], Path(args[1]).resolve())
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        sys.exit(f'작업 중단: {e}')

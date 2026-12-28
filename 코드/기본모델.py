"""Downloads the public base model (about 3 GB) into 모델/기본 and checks every file. Files that are already right are kept.

  python 코드/기본모델.py          download what is missing
  python 코드/기본모델.py check    only compare with Hugging Face, download nothing
"""
import hashlib, json, sys, urllib.request
from pathlib import Path
import paths

ROOT = paths.BASE
LIST = json.loads(Path(__file__).with_name('기본모델.json').read_text(encoding='utf8'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(url, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(p.name + '.part')
    with urllib.request.urlopen(url, timeout=60) as r, part.open('wb') as f:
        size, got = int(r.headers.get('Content-Length') or 0), 0
        while b := r.read(1 << 22):
            f.write(b)
            got += len(b)
            if size > 1 << 24:
                print(f'\r  {got >> 20} / {size >> 20} MB', end='', flush=True)
    print()
    return part


for name, (repo, rev, file, want) in LIST.items():
    p, url = ROOT / name, f'https://huggingface.co/{repo}/resolve/{rev}/{file}'
    if sys.argv[1:] == ['check']:
        class Stop(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a):
                return None
        try:
            r = urllib.request.build_opener(Stop).open(urllib.request.Request(url, method='HEAD'), timeout=30).headers
        except urllib.error.HTTPError as e:
            r = e.headers if e.code in (301, 302, 307, 308) else sys.exit(f'{url}: {e}')
        tag = (r.get('X-Linked-ETag') or '').strip('"')
        if len(tag) != 64:                                       # small file: compare the contents
            tag = hashlib.sha256(urllib.request.urlopen(url, timeout=30).read()).hexdigest()
        print('같음' if tag == want else '다름', name)
        continue
    if p.exists() and sha(p) == want:
        continue
    print('받는 중:', name, flush=True)
    part = fetch(url, p)
    if sha(part) != want:
        part.unlink()
        sys.exit(f'{name}: 내려받은 파일이 다릅니다. 다시 실행해 주세요.')
    part.replace(p)
print('기본 모델 확인 끝')

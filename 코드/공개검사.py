"""Git runs this before every commit: stops when a file holds the user's name, number or server, or is not text."""
import json, re, subprocess, sys
from pathlib import Path

top = Path(__file__).resolve().parent.parent
git = lambda *a: subprocess.run(['git', '-c', 'core.quotepath=off', *a], cwd=top, capture_output=True, check=True).stdout
conf = top / '손글씨변환/설정.json'
if not conf.exists():
    sys.exit('손글씨변환/설정.json이 없어 개인정보를 검사할 수 없습니다.')
c = json.loads(conf.read_text(encoding='utf8'))
user, _, host = c['서버']['주소'].partition('@')
ban = [w for w in (c['이름'], c['학번'], user, host, c['서버']['폴더'], Path(c['서버']['키']).name, Path.home().as_posix(), str(Path.home()), *c['서버로_보내지_않을_말']) if len(w) > 1]
bad = []
for name in git('diff', '--cached', '--name-only', '--diff-filter=d', '-z').decode('utf8').split('\0')[:-1]:
    data = git('show', f':{name}')
    try:
        text = data.decode('utf8')
    except UnicodeDecodeError:
        bad.append(f'{name}: 글이 아닌 파일')
        continue
    if len(data) > 200_000:
        bad.append(f'{name}: 너무 큼')
    for n, line in enumerate(text.splitlines(), 1):
        if any(b in line or b in name for b in ban) or re.search(r'\b20\d{8}\b(?<!2020000000)|\b(?!127\.|0\.)\d{1,3}(\.\d{1,3}){3}\b|BEGIN [A-Z ]*PRIVATE KEY', line):
            bad.append(f'{name}:{n}')
if bad:
    sys.exit('개인정보로 보이는 것이 있어 커밋을 멈춥니다.\n' + '\n'.join(bad))
print('공개 검사 통과')

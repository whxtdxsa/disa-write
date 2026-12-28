"""Checks the labelled lines and adds them to the one training set. Rows are only added at the end: old row numbers are used as references."""
import base
import json, re, shutil, time
from difflib import SequenceMatcher
import cut, paths

KIND = {'물리': 'lab_phys_', '화학': 'lab_', '태블릿': 'ink_', '단어': 'words', '기타': 'note_'}
TRAIN = paths.train()
META = TRAIN / 'metadata.jsonl'
read = lambda p: [json.loads(t) for t in p.read_text(encoding='utf8').splitlines()]
key = lambda t: re.sub(r'[\s.,()]', '', t)


def ban():
    f = base.top / '손글씨변환/설정.json'
    c = json.loads(f.read_text(encoding='utf8')) if f.exists() else {}
    return [w for w in (c.get('이름'), c.get('학번'), *c.get('서버로_보내지_않을_말', [])) if w]


def check(folder):
    """-> [line, ...] that may be used; prints what has to be mended. None while something is wrong."""
    cut.refresh(folder)
    from PIL import Image
    tests = [key(r['text']) for d in (paths.HW8, paths.PHYS) for r in read(d / 'metadata.jsonl')]
    old = {(key(r['text']), r['source']) for r in read(META)}
    known = {c for r in read(META) for c in r['text']}
    wrong, good, new = [], [], {}
    for r in cut.load(folder)['줄들']:
        n, t = r['번호'], r['글'].strip()
        if t == '버림':
            continue
        f = folder / f'줄/{n:03d}.png'
        if not t:
            wrong.append(f'{n}번: 글이 비어 있습니다. 못 쓰는 줄이면 "버림"이라고 적습니다.')
        elif any(b in t.replace(' ', '') for b in ban()) or re.search(r'\d{7,}', re.sub(r'[\s-]', '', t)):
            wrong.append(f'{n}번: 개인정보로 보입니다. "버림"으로 바꿉니다.')
        elif re.search('[←-⇿]', t):
            wrong.append(f'{n}번: 화살표가 든 줄은 배우지 않습니다. "버림"으로 바꿉니다.')
        elif len(key(t)) > 5 and any(SequenceMatcher(None, key(t), v, autojunk=False).ratio() > .85 for v in tests):
            wrong.append(f'{n}번: 검증용 글과 같습니다. 배우면 비교가 무의미해지니 "버림"으로 바꿉니다.')
        elif not f.exists():
            wrong.append(f'{n}번: 그림이 없습니다. 줄의 자리를 고칩니다.')
        else:
            im = Image.open(f)
            per = im.width / im.height / len(key(t))             # width of a letter in line heights
            if not .18 < per < 1.6:
                print(f'{n}번: 글자 수와 그림 길이가 맞지 않아 보입니다. 다시 봅니다. ({t})')
            for c in set(t) - known - {' '}:
                new.setdefault(c, []).append(n)
            good.append(r)
    if new:
        print('처음 배우는 글자:', ', '.join(f'{c}({v[0]}번)' for c, v in sorted(new.items())))
    print(f'쓸 줄 {len(good)}개')
    if wrong:
        print('고칠 것:\n' + '\n'.join(wrong))
        return None
    if not good:
        print('쓸 줄이 없습니다.')
        return None
    print('검사 통과')
    return good


history = lambda: json.loads(base.LOG.read_text(encoding='utf8')) if base.LOG.exists() else []
write_history = lambda h: base.LOG.write_text(json.dumps(h, ensure_ascii=False, indent=1), encoding='utf8')


def add(folder, kind):
    name, h = folder.name, history()
    if any(b['이름'] == name for b in h):
        raise SystemExit(f'{name}은(는) 이미 데이터에 들어 있습니다.')
    good = check(folder)
    if not good:
        raise SystemExit(1)
    rows = read(META)
    shutil.copy2(META, base.top / '데이터/metadata_이전.jsonl')
    first = len(rows) + 1
    for r in good:
        rows.append(dict(file_name=f'line_{len(rows) + 1:04d}.png', text=r['글'].strip(), source=KIND[kind] + (name if KIND[kind].endswith('_') else ''), batch=name))
        shutil.copy2(folder / f"줄/{r['번호']:03d}.png", TRAIN / rows[-1]['file_name'])
    META.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf8')
    write_history(h + [dict(이름=name, 종류=kind, 처음=first, 끝=len(rows), 날짜=time.strftime('%Y-%m-%d'))])
    print(f'{len(good)}줄을 데이터에 더했습니다. {first}~{len(rows)}번, 모두 {len(rows)}줄')


def remove(name):
    """Takes the last batch out again."""
    h = history()
    if not h or h[-1]['이름'] != name:
        raise SystemExit('마지막에 더한 것만 뺄 수 있습니다: ' + (h[-1]['이름'] if h else '없음'))
    rows, b = read(META), h[-1]
    gone = [r for r in rows if r.get('batch') == name]
    assert len(rows) == b['끝'] and gone == rows[b['처음'] - 1:]
    META.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows[:b['처음'] - 1]), encoding='utf8')
    for r in gone:
        (TRAIN / r['file_name']).unlink()                        # the originals stay in 작업/NAME/줄
    write_history(h[:-1])
    print(f'{name} {len(gone)}줄을 뺐습니다. 모두 {b["처음"] - 1}줄')

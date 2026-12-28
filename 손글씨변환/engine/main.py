"""손글씨변환

  run start 물리|화학 파일 [이름]   읽어서 작업/이름/ 을 만든다 (물리: 초안.txt, 화학: 빈칸_*.png와 답안.json)
  run check 이름                  초안이나 답안을 검사한다
  run write 이름 [--pc]           글씨를 만들고 완성/이름_손글씨.pdf 를 만든다 (--pc: 서버 없이 이 PC의 CPU로)
  run pick  이름 3b 7c            확인표의 3번은 b, 7번은 c로 바꾸고 다시 만든다
  run redo  이름 3,7              그 번호의 후보를 더 만들고 다시 만든다
  run list                       작업 목록
"""
import json, re, sys
from pathlib import Path
import base


def tool(task):
    import form, physics
    return {'물리': physics, '화학': form}[task]


def say(stop, look):
    for t in look: print('  확인:', t)
    for t in stop: print('  막힘:', t)
    print('검사 통과' if not stop else f'막힌 곳 {len(stop)}개를 고친 뒤 다시 하세요.')
    return not stop


def job(name):
    folder = base.JOBS / name
    if not (folder / '작업.json').exists():
        sys.exit(f'작업이 없습니다: {name}. run list로 이름을 확인하세요.')
    return folder, json.loads((folder / '작업.json').read_text(encoding='utf8'))


def phrases(folder, info):
    t = tool(info['태스크'])
    return list(dict.fromkeys(t.phrases(*t.parse(folder)) + t.figure_phrases(folder))) if info['태스크'] == '물리' else t.phrases(folder)


def build(folder, info, bank, texts):
    import pymupdf
    pdf, missing = tool(info['태스크']).write(folder, bank, folder.name)
    if missing: print('쓰지 못한 구절:', missing)
    for p in folder.glob('쪽_*.png'): p.unlink()
    doc = pymupdf.open(pdf)
    for n, p in enumerate(doc, 1): p.get_pixmap(dpi=140).save(folder / f'쪽_{n}.png')
    (folder / '구절.json').write_text(json.dumps(texts, ensure_ascii=False, indent=0), encoding='utf8')
    pages = bank.sheet(texts, folder)
    bad = [f'{n}({bank.data[t][0]["weak"] + bank.data[t][0]["wrong"] or "검사"})' for n, t in enumerate(texts, 1)
           if not bank.data[t][0].get('eye') and (not bank.data[t][0]['good'] or bank.data[t][0]['weak'] or bank.data[t][0]['wrong'])]
    print(f'완성: {pdf} ({len(doc)}쪽)\n눈으로 볼 것: {folder}의 쪽_1~{len(doc)}.png, 확인표_1~{pages}.png\n먼저 볼 번호: {", ".join(bad) or "없음"}')


def main(a):
    if not a or a[0] not in ('start', 'check', 'write', 'pick', 'redo', 'list'):
        sys.exit(__doc__)
    if a[0] == 'list':
        for f in sorted(base.JOBS.glob('*/작업.json')):
            print(f.parent.name, json.loads(f.read_text(encoding='utf8'))['태스크'], '완성' if (base.DONE / f'{f.parent.name}_손글씨.pdf').exists() else '작업 중')
        return
    if a[0] == 'start':
        if len(a) < 3 or a[1] not in ('물리', '화학'):
            sys.exit('run start 물리|화학 파일 [이름]')
        src = next((p for p in (Path(a[2]), base.IN / a[2]) if p.is_file()), None) or sys.exit(f'파일이 없습니다: {a[2]}')
        name = re.sub(r'[\\/:*?"<>|]', '_', a[3] if len(a) > 3 else src.stem)
        folder = base.JOBS / name
        if (folder / '작업.json').exists():
            sys.exit(f'같은 이름의 작업이 있습니다: {name}. 다른 이름을 붙이세요.')
        folder.mkdir(parents=True, exist_ok=True)
        tool(a[1]).start(src.resolve(), folder)
        (folder / '작업.json').write_text(json.dumps({'태스크': a[1], '원본': str(src.resolve())}, ensure_ascii=False, indent=1), encoding='utf8')
        print(f'작업 폴더: {folder}')
        if a[1] == '물리': say(*tool('물리').check(folder))
        return
    folder, info = job(a[1])
    if a[0] == 'check':
        sys.exit(0 if say(*tool(info['태스크']).check(folder)) else 1)
    import hand, remote
    bank = hand.Bank(remote.conf()['글씨체'][info['태스크']])
    if a[0] == 'write':
        if not say(*tool(info['태스크']).check(folder)): sys.exit(1)
        texts = phrases(folder, info)
        bank.get(texts, local='--pc' in a)
    else:
        texts = json.loads((folder / '구절.json').read_text(encoding='utf8'))
        if a[0] == 'pick':
            for v in a[2:]:
                n, c = re.fullmatch(r'(\d+)([abc])', v).groups()
                bank.pick(texts[int(n) - 1], 'abc'.index(c))
        else:
            bank.get([texts[int(n) - 1] for n in a[2].split(',')], local='--pc' in a, again=True)
        if set(phrases(folder, info)) - set(bank.data): sys.exit('초안이나 답안이 바뀌었습니다. run write를 다시 하세요.')
        texts = phrases(folder, info)
    build(folder, info, bank, texts)


main(sys.argv[1:])

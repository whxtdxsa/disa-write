"""화학: a printed form stays as it is; answers are written into its blanks."""
import json, re, shutil
from pathlib import Path
import base
import hand as H
import physics
import report as R
import text as X
import write_doc as W


def start(src, folder):
    if src.suffix.lower() != '.pdf':
        raise SystemExit('양식은 PDF로 주세요. 인쇄된 모양을 그대로 남겨야 합니다.')
    pdf = folder / f'{folder.name}.pdf'
    shutil.copyfile(src, pdf)
    W.RUNS = base.JOBS
    W.find(pdf)
    for p in folder.glob('areas_*.png'):
        p.replace(folder / p.name.replace('areas', '빈칸'))
    (folder / 'question.md').unlink()
    job, rows = json.loads((folder / 'job.json').read_text(encoding='utf8')), []
    name = dict(gap='빈 곳', cell='표 칸', insert='자리 없음(쪽을 늘려 씀)')
    for a in job['areas']:
        rows.append(f"- {a['id']}번 · {a['page']}쪽 · {name[a['kind']]} · {W.room(a)} · {a['question'] or '(질문 글 없음)'}")
    (folder / '빈칸.md').write_text('# 빈칸 목록\n\n번호는 `빈칸_*.png`의 번호와 같다. 답은 `답안.json`에 적는다. 쓰지 않을 칸은 비워 둔다.\n\n' + '\n'.join(rows) + '\n', encoding='utf8')
    if not (folder / '답안.json').exists():
        (folder / '답안.json').write_text(json.dumps({str(a['id']): '' for a in job['areas']}, ensure_ascii=False, indent=1), encoding='utf8')


def load(folder):
    job = json.loads((folder / 'job.json').read_text(encoding='utf8'))
    raw = json.loads((folder / '답안.json').read_text(encoding='utf-8-sig'))
    return job, {k: str(v).strip() for k, v in raw.items() if str(v).strip()}


def plan(folder):
    """job with marked answers and the lines they make. The wider of the two measures decides where a line ends."""
    job, answers = load(folder)
    W.units = lambda t, old=R.units: max(old(R.plain(t)), R.room(t))
    lines = []
    for a in job['areas']:
        a['answer'] = '\n'.join(X.mark(l) for l in answers.get(str(a['id']), '').split('\n'))
        if a['answer'].strip():
            p = W.plan_area(a)
            lines.append((a, p))
    return job, lines


def phrases(folder):
    return H.needed([l for _, p in plan(folder)[1] for l in p['lines']])


def check(folder):
    stop, look = [], []
    job, answers = load(folder)
    ids = {str(a['id']): a for a in job['areas']}
    if set(answers) - set(ids): stop.append(f'없는 번호: {sorted(set(answers) - set(ids))}')
    if not answers: return stop + ['답안.json이 비어 있습니다.'], look
    for k, t in answers.items():
        if re.search(r'\\[a-zA-Z]+|\$|\*\*|[\U0001F000-\U0001FAFF]', t): stop.append(f'{k}번: LaTeX, 마크다운, 이모지는 쓸 수 없습니다.')
        if '//' in t: stop.append(f'{k}번: 빈칸 안에서는 분수를 a/b로 적어 주세요.')
        if '→' in t: look.append(f'{k}번: 화살표 자리는 비워 둡니다. 직접 그려 주세요.')
        if re.search('이름|성명|학번|분반|서명', ids.get(k, {}).get('question', '')): look.append(f'{k}번: 이름이나 학번 칸으로 보입니다. 직접 쓰는 편이 좋습니다.')
    for a, p in plan(folder)[1]:
        if a['kind'] == 'cell' and p['scale'] < .7: look.append(f"{a['id']}번: 칸이 좁아 글씨가 {p['scale']:.0%}로 줄어듭니다.")
        if a['kind'] == 'gap' and not p['fits']: look.append(f"{a['id']}번: {len(p['lines'])}줄이라 자리가 모자랍니다. 쪽을 늘려 씁니다.")
    empty = [k for k in ids if k not in answers]
    if empty: look.append('비워 두는 칸: ' + ', '.join(empty))
    look += physics.signs([f for _, p in plan(folder)[1] for l in p['lines'] for f in X.formulas(l)])
    return stop, look + physics.common(phrases(folder))


def write(folder, bank, name):
    job, _ = plan(folder)
    tmp = folder / 'job_쓰기.json'
    job['pdf'] = str(folder / f'{folder.name}.pdf')
    tmp.write_text(json.dumps(job, ensure_ascii=False), encoding='utf8')
    h = H.Hand(bank)
    W.write(tmp, hand=h)
    tmp.unlink()
    for p in folder.glob('final_*.png'):
        p.unlink()
    out = base.DONE / f'{name}_손글씨.pdf'
    (folder / f'{folder.name}_필기.pdf').replace(out)
    return out, h.missing

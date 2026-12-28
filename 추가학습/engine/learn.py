"""Training on the GPU server: send what changed, train two halves further, mix, compare with the present model, fetch, adopt."""
import base
import hashlib, io, json, re, tarfile, time
from pathlib import Path
import data, paths, remote

LIST = paths.MODELS / '목록.json'
CONF = base.top / '손글씨변환/설정.json'
models = lambda: json.loads(LIST.read_text(encoding='utf8'))
FAST = 'runs/study/improve/fast'


def write(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding='utf8')


def push():
    """Programs, training set and test sets; only files that differ from those on the server."""
    want = {}
    for p in [*paths.code.glob('*.py'), *(paths.code / 'tools').glob('*.py')]:
        want[p.relative_to(paths.code).as_posix()] = p.read_bytes().replace(b'\r\n', b'\n')
    want['next.slurm'] = (Path(__file__).parent / 'next.slurm').read_bytes().replace(b'\r\n', b'\n')
    for d, to in ((paths.train(), 'data/train'), (paths.HW8, 'data/eval_hw8'), (paths.PHYS, 'data/eval_phys')):
        want |= {f'{to}/{p.name}': p.read_bytes() for p in d.iterdir() if p.is_file()}
    have = dict(reversed(l.split('  ', 1)) for l in remote.ssh(
        "mkdir -p data/train logs; find *.py next.slurm tools data/train data/eval_hw8 data/eval_phys -type f ! -path '*__pycache__*' -exec md5sum {} + 2>/dev/null || true").decode().splitlines())
    send = {k: v for k, v in want.items() if have.get(k) != hashlib.md5(v).hexdigest()}
    if send:
        remote.ssh('umask 077; tar xf -', remote.pack(send))
    print(f'서버에 보낸 파일 {len(send)}개, 그대로인 파일 {len(want) - len(send)}개')


def submit(args, after=()):
    c = remote.conf()['서버']
    dep = f"--dependency=afterok:{':'.join(after)} --kill-on-invalid-dep=yes " if after else ''
    ex = f"--exclude={','.join(c['쓰지_않을_컴퓨터'])} " if c['쓰지_않을_컴퓨터'] else ''
    return remote.ssh(f'sbatch --parsable {dep}{ex}next.slurm {args}').decode().strip()


def train(name=None, steps=1000):
    m = models()
    now = m['지금']
    parts = m['모델'][now]['섞음']
    new = [b['이름'] for b in data.history() if b['이름'] not in m['모델'][now].get('배운_것', [])]
    if not new:
        raise SystemExit('지금 모델이 아직 배우지 않은 새 글씨가 없습니다. 먼저 run add로 더합니다.')
    if any(not re.fullmatch(r'[\w-]+', b) for b in new):
        raise SystemExit(f'이름에는 글자, 숫자, -, _만 씁니다: {new}')
    name = name or 'n' + str(1 + max([int(k[1:]) for k in m['모델'] if re.fullmatch(r'n\d+', k)] or [0]))
    if name in m['모델'] or not re.fullmatch(r'\w+', name, re.ASCII):
        raise SystemExit(f'{name}: 이미 있거나 쓸 수 없는 이름입니다.')
    if len(parts) != 2:
        raise SystemExit(f'{now}를 이룬 두 모델을 몰라 이어서 학습할 수 없습니다.')
    if remote.ssh(f'ls runs/study/{name}.safetensors runs/study/{name}[ab].safetensors 2>/dev/null || true').strip():
        raise SystemExit(f'서버에 {name}이(가) 이미 있습니다.')
    push()
    for p in (*parts, now, 'vae_user', 'ref_v5'):                # a new server gets the adapters too
        f = f'runs/study/{p}.safetensors'
        if remote.ssh(f'[ -f {f} ] && echo yes || true').strip() != b'yes':
            print('모델을 보냅니다:', p, flush=True)
            remote.ssh(f'umask 077; cat > {f}.part && mv {f}.part {f}', (paths.MODELS / f'{p}.safetensors').read_bytes())
    a, b = parts
    env = f"DISA_NEW={','.join(new)}"
    c = remote.conf()['서버']
    ex = f"--exclude={','.join(c['쓰지_않을_컴퓨터'])} " if c['쓰지_않을_컴퓨터'] else ''
    half = lambda start, out, noise: remote.ssh(f'{env} sbatch --parsable {ex}next.slurm part {start} {out} {steps} {noise}').decode().strip()
    jobs = [half(a, name + 'a', 0), half(b, name + 'b', .4)]
    jobs.append(submit(f'test {now} {name} {name}a {name}b', jobs))
    m['모델'][name] = dict(상태='학습 중', 바탕=now, 섞음={name + 'a': .5, name + 'b': .5}, 배운_것=m['모델'][now].get('배운_것', []) + new, 작업=jobs, 날짜=time.strftime('%Y-%m-%d'))
    write(LIST, m)
    print(f'{name} 학습을 맡겼습니다. 새 글씨: {", ".join(new)}. 작업 번호 {", ".join(jobs)}\n차례를 기다리는 시간을 빼면 20~30분쯤 걸립니다. run status {name}')


def status(name):
    r = models()['모델'][name]
    q = remote.ssh(f"squeue -h -j {','.join(r['작업'])} -o '%i %T %M %R' 2>/dev/null || true").decode().strip()
    print(q or '서버에서 도는 작업이 없습니다.')
    ok = 0
    for what, i in zip(('앞쪽 학습', '뒤쪽 학습', '비교'), r['작업']):
        log = remote.ssh(f'tail -n 3 logs/{i}.out 2>/dev/null; tail -n 2 logs/{i}.err 2>/dev/null || true').decode('utf8', 'replace').strip()
        good = 'JOBOK' in log
        ok += good
        print(f'[{what} {i}]', '끝' if good else log or '아직 시작하지 않음')
    if ok == 3:
        print(f'모두 끝났습니다. run compare {name}')
    elif not q:
        print(f'실패한 작업이 있습니다. 까닭을 본 뒤 run drop {name}으로 지우고 다시 학습합니다.')


def fetch(name):
    m = models()
    out = paths.TESTS / name
    out.mkdir(exist_ok=True)
    if b'JOBOK' not in remote.ssh(f"tail -n 2 logs/{m['모델'][name]['작업'][-1]}.out 2>/dev/null || true"):
        raise SystemExit('아직 비교가 끝나지 않았습니다. run status ' + name)
    with tarfile.open(fileobj=io.BytesIO(remote.ssh(f'cd {FAST}/{name} && tar cf - report.txt compare_*.png'))) as t:
        t.extractall(out, filter='data')
    for p in (name, name + 'a', name + 'b'):
        f = paths.MODELS / f'{p}.safetensors'
        if not f.exists():
            b = remote.ssh(f'cat runs/study/{p}.safetensors')
            if hashlib.md5(b).hexdigest() != remote.ssh(f'md5sum runs/study/{p}.safetensors').decode().split()[0]:
                raise SystemExit(f'{p}을(를) 받는 중에 깨졌습니다. 다시 합니다.')
            f.write_bytes(b)
    m['모델'][name]['상태'] = '비교 끝'
    write(LIST, m)
    print((out / 'report.txt').read_text(encoding='utf8'))
    print(f'like는 작을수록, read는 클수록 좋습니다. "{name} new"와 "{m["모델"][name]["바탕"]} new"를 견줍니다.\n그림을 눈으로 꼭 봅니다: {out}의 compare_phys.png, compare_hw8.png, compare_hold.png')


def adopt(name):
    m = models()
    if name not in m['모델'] or not (paths.MODELS / f'{name}.safetensors').exists():
        raise SystemExit(f'{name} 모델이 이 PC에 없습니다. 먼저 run compare {name}')
    before, m['지금'] = m['지금'], name
    write(LIST, m)
    c = json.loads(CONF.read_text(encoding='utf8'))
    c['모델'] = name
    write(CONF, c)
    print(f'기본 모델을 {before}에서 {name}(으)로 바꿨습니다. 되돌리려면 run adopt {before}')


def drop(name):
    """Removes a trial model from the list, this PC and the server."""
    m = models()
    r = m['모델'].get(name)
    if not r or '작업' not in r or name == m['지금'] or any(name == v.get('바탕') for v in m['모델'].values()):
        raise SystemExit(f'{name}은(는) 지울 수 없습니다. 지금 쓰는 모델이거나, 다른 모델의 바탕이거나, 여기서 학습한 것이 아닙니다.')
    remote.ssh(f"scancel {' '.join(r['작업'])} 2>/dev/null || true")
    names = (name, name + 'a', name + 'b')
    remote.ssh(f"rm -rf {FAST}/{name} " + ' '.join(f'runs/study/{n}.safetensors runs/study/{n}.jsonl' for n in names))
    for n in names:
        (paths.MODELS / f'{n}.safetensors').unlink(missing_ok=True)
    del m['모델'][name]
    write(LIST, m)
    print(f'{name}을(를) 지웠습니다.')

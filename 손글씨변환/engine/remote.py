"""Phrases -> candidates, on the GPU server or (slowly) on this PC."""
import hashlib, io, json, os, re, subprocess, sys, tarfile, time
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent
CONF = base / '설정.json'
conf = lambda: json.loads(CONF.read_text(encoding='utf8'))


def ssh(command, data=None, tries=3):
    c = conf()['서버']
    for n in range(tries):
        r = subprocess.run(['ssh', '-i', os.path.expanduser(c['키']), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', c['주소'],
                            f"cd {c['폴더']} && {command}"], input=data, capture_output=True)
        if r.returncode != 255:
            break
        time.sleep(5 * (n + 1))
    if r.returncode:
        raise RuntimeError(f"server: {r.stderr.decode('utf8', 'replace')[-600:]}")
    return r.stdout


def pack(files):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode='w') as t:
        for name, data in files.items():
            i = tarfile.TarInfo(name)
            i.size, i.mode = len(data), 0o600
            t.addfile(i, io.BytesIO(data))
    return b.getvalue()


def guard(phrases):
    """Nothing that names the user leaves this PC."""
    ban = conf()['이름'], conf()['학번'], *conf().get('서버로_보내지_않을_말', [])
    bad = [t for t in phrases if any(b in t.replace(' ', '') for b in ban) or re.search(r'\d{7,}', re.sub(r'[\s-]', '', t))]
    if bad:
        sys.exit(f'개인정보로 보이는 구절이 있어 멈춥니다. 초안이나 답안에서 빼 주세요: {bad}')


def on_server(job, out):
    n = len(job['phrases'])
    parts = 2 if n > 45 else 1                                   # at most two GPUs at a time
    name = 'runs/doc/job_' + hashlib.sha1((json.dumps(job) + str(time.time())).encode()).hexdigest()[:10]
    lf = lambda p: p.read_bytes().replace(b'\r\n', b'\n')
    ssh(f'umask 077; mkdir -p {name} && tar xf - -C {name}', pack({'job.json': json.dumps(job, ensure_ascii=False).encode(),
        'compose.py': lf(here / 'compose.py'), 'compose.slurm': lf(here / 'compose.slurm')}))
    submit = lambda k: ssh(f"sbatch --parsable --exclude={','.join(conf()['서버']['쓰지_않을_컴퓨터'])} {name}/compose.slurm {name} {k} {parts}").decode().strip()
    ids, start, shown = {k: submit(k) for k in range(parts)}, time.time(), ''
    print(f'{n}구절을 서버에 맡겼습니다. 작업 번호 {", ".join(ids.values())}', flush=True)
    retry = 0
    while True:
        time.sleep(8)
        state = ssh(f"squeue -h -j {','.join(ids.values())} -o '%i %T %M %R' 2>/dev/null || true").decode().strip()
        if state != shown and re.sub(r'\d+:\d+', '', state) != re.sub(r'\d+:\d+', '', shown):
            print(state or '작업이 끝났습니다.', flush=True)
        shown = state
        if not state:
            again = {}
            for k, i in ids.items():
                log = ssh(f'cat logs/{i}.out; tail -n 5 logs/{i}.err').decode('utf8', 'replace')
                if 'JOBOK' in log:
                    print('\n'.join(l for l in log.splitlines() if 'candidates' in l or 'ALLOK' in l), flush=True)
                    continue
                m = re.search(r'BADGPU (\S+)', log)
                if not m or retry >= 2:
                    raise RuntimeError(f'서버 작업 {i}이 실패했습니다. 자료는 {name}에 남아 있습니다.\n{log[-1500:]}')
                c = conf(); c['서버']['쓰지_않을_컴퓨터'].append(m[1])
                CONF.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding='utf8')
                print(f'{m[1]}의 GPU를 쓸 수 없어 다른 컴퓨터로 다시 보냅니다.', flush=True)
                again[k] = submit(k)
            if not again:
                break
            ids, retry = again, retry + 1
        if time.time() - start > 3600:
            raise RuntimeError(f"한 시간이 지나도 끝나지 않았습니다. 작업 번호 {list(ids.values())}, 자료 {name}")
    data = ssh(f"cd {name} && tar cf - *.png [0-9]*.json [0-9]*.npz")
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(out, filter='data')
    if not re.fullmatch(r'runs/doc/job_[0-9a-f]{10}', name):
        raise RuntimeError(name)
    ssh(f'rm -r {name}')                                         # results are here now
    print(f'글씨를 받았습니다. {time.time() - start:.0f}초', flush=True)


def on_pc(job, out):
    job = job | dict(quick=True, refs=job.get('refs') or {'phys': [1255, 1261], 'chem': [202, 207]}[job['style']])
    (out / 'job.json').write_text(json.dumps(job, ensure_ascii=False), encoding='utf8')
    print('이 PC의 CPU로 씁니다. 구절마다 몇십 초씩 걸릴 수 있습니다.', flush=True)
    subprocess.run([sys.executable, str(here / 'compose.py'), str(out), '0', '1'], check=True,
                   env=os.environ | {'DISA_CPU': '1', 'PYTHONUTF8': '1'})

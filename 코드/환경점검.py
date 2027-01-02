"""Offline readiness checks, plus an optional read-only Slurm connection check."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from importlib import metadata
import paths
import 개인자료 as private


def packages():
    from packaging.requirements import Requirement
    todo = ['torch','torchvision','pymupdf']
    for name in ('requirements.txt','requirements-writer.txt'):
        for line in (paths.code / name).read_text('utf8').splitlines():
            if line.strip() and not line.startswith(('#','-')):
                todo.append(line)
    bad = []
    for name in todo:
        req = Requirement(name)
        if req.marker and not req.marker.evaluate():
            continue
        try:
            v = metadata.version(req.name)
            if v not in req.specifier:
                bad.append(f'{req.name} {v}')
        except metadata.PackageNotFoundError:
            bad.append(req.name)
    if bad:
        raise ValueError('설치 상태 확인 필요: '+', '.join(bad))
    return '설치 목록 확인 완료'


def base_model():
    items = json.loads((paths.code/'기본모델.json').read_text('utf8'))
    for name, spec in items.items():
        with (paths.BASE/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != spec[-1]:
                raise ValueError(f'기본 모델 검증 실패: {name}')
    return f'{len(items)}개 파일 일치'


def adapters():
    from safetensors import safe_open
    private.check()
    index = json.loads(private.INDEX.read_text('utf8'))
    parts = index['모델'][index['지금']]['섞음']
    if len(parts) != 2:
        raise ValueError('추가학습용 모델 두 개를 확인하세요.')
    for name in [index['지금'],*parts,'ref_v5','vae_user']:
        with safe_open(str(paths.MODELS/f'{name}.safetensors'),framework='numpy') as f:
            if not f.keys():
                raise ValueError('비어 있는 모델: '+name)
    return '현재 모델과 추가학습용 가중치 구조 정상'


def device():
    import torch, torchvision, pymupdf
    if torch.cuda.is_available():
        torch.zeros(1,device='cuda')
        return torch.cuda.get_device_name()
    return 'CPU 사용 가능. 로컬 CUDA 없음'


def server():
    if not shutil.which('ssh') or not Path(paths.private('서버')['키']).expanduser().is_file():
        raise ValueError('SSH 프로그램과 이 PC의 키 경로를 확인하세요.')
    sys.path.insert(0,str(paths.SERVER_ENGINE))
    import remote
    try:
        result = remote.ssh('test -x .venv/bin/python && test -d pilot/model && command -v sbatch >/dev/null && command -v squeue >/dev/null && echo READY',tries=1)
    except RuntimeError:
        raise ValueError('서버 연결, 인증 또는 서버 폴더와 실행 환경을 확인하세요.') from None
    if result.strip().splitlines()[-1:] != [b'READY']:
        raise ValueError('서버 실행 환경 확인 실패')
    return 'SSH 접속, 서버 Python, 모델 폴더와 Slurm 명령 확인. 작업 제출 없음'


def diagnose(online=False):
    print('Python',sys.version.split()[0], '· 여유 공간',shutil.disk_usage(paths.top).free >> 30,'GiB')
    checks = [('패키지',packages),('기본 모델',base_model),('개인 자료',adapters),('장치',device)]
    if online:
        checks.append(('서버',server))
    else:
        print('서버 접속 생략. 점검 --서버로 확인할 수 있습니다.')
    errors = 0
    for label, fn in checks:
        try:
            print(f'[정상] {label} · {fn()}')
        except (Exception,SystemExit) as e:
            print(f'[확인 필요] {label} · {e}')
            errors += 1
    if errors:
        sys.exit(1)

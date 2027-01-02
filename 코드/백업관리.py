"""Private snapshot chain. A single catalog indexes immutable archives, beginning with the legacy ZIP."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import tempfile
import zipfile

import paths
import 개인자료 as private

CATALOG = '백업정보.json'
SETTINGS = paths.SETTINGS.relative_to(paths.top).as_posix()
META = (paths.train() / 'metadata.jsonl').relative_to(paths.top).as_posix()
INDEX = private.INDEX.relative_to(paths.top).as_posix()


def save(path, value):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=1)
    os.replace(f.name, path)


def digest(stream, name=''):
    if name == SETTINGS:
        config = json.load(stream)
        config['서버'].pop('키', None)
        return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def sha(p, name=''):
    with p.open('rb') as f:
        return digest(f, name)


def validate(name, parents):
    p = paths.top / name
    if (not name or ':' in name or '\\' in name or
            any(s in ('', '.', '..') or s.endswith((' ', '.')) or PureWindowsPath(s).is_reserved()
                for s in name.split('/')) or paths.top not in p.parents or
            not private.allowed(p) or p.is_symlink()):
        raise ValueError(f'허용되지 않은 파일: {name}')
    if p.parent not in parents:
        if p.parent.resolve() != p.parent:
            raise ValueError(f'연결된 폴더: {p.parent}')
        parents.add(p.parent)
    return p


def revision():
    try:
        def git(*args):
            return subprocess.check_output(['git', *args], cwd=paths.top, stderr=subprocess.DEVNULL,
                                           timeout=10).decode().strip()
        return git('rev-parse', 'HEAD') + (' + 로컬 변경' if git('status','--porcelain') else '')
    except (OSError, subprocess.SubprocessError):
        return 'Git 정보 없음'


def archive_info(path, parent):
    with zipfile.ZipFile(path) as z:
        changes, seen, parents = {}, set(), set()
        for item in z.infolist():
            name = item.filename
            validate(name, parents)
            if name.casefold() in seen:
                raise ValueError('압축 파일에 중복 경로가 있습니다.')
            seen.add(name.casefold())
            with z.open(item) as f:
                changes[name] = digest(f, name)
        if not parent:
            model = json.loads(z.read(INDEX))['지금']
            count = len(z.read(META).splitlines())
        else:
            model = paths.private('모델')
            count = len((paths.top / META).read_bytes().splitlines())
    return dict(file=path.name, sha256=sha(path), parent=parent, changes=changes,
                model=model, rows=count, git=revision(), time=datetime.now().astimezone().isoformat(timespec='seconds'))


def history(folder):
    file = folder / CATALOG
    if not file.exists():
        return []
    versions = json.loads(file.read_text('utf8'))
    parent = ''
    for i,v in enumerate(versions):
        if v['file'] != (f'변경_{i:05d}.zip' if i else paths.BACKUP_ZIP) or v['parent'] != parent:
            raise ValueError('백업 순서 또는 이전 버전 정보가 다릅니다.')
        if not (folder / v['file']).is_file():
            raise ValueError(f"누락된 묶음: {v['file']}")
        parent = v['sha256']
    return versions


def snapshot(versions):
    return {k: (v['file'], h) for v in versions for k,h in v['changes'].items()}


def verify(folder, versions):
    for v in versions:
        src = folder / v['file']
        if sha(src) != v['sha256']:
            raise ValueError(f'손상된 백업: {src.name}')
        with zipfile.ZipFile(src) as z:
            if sorted(z.namelist()) != sorted(v['changes']):
                raise ValueError(f'백업정보와 파일 목록이 다릅니다: {src.name}')


def remember(versions):
    save(paths.BACKUP_STATE, {'version':versions[-1]['sha256']})


def local_version(versions):
    if not paths.BACKUP_STATE.exists():
        return 0
    state = json.loads(paths.BACKUP_STATE.read_text('utf8'))['version']
    for i,v in enumerate(versions, 1):
        if v['sha256'] == state:
            return i
    raise ValueError('이 PC의 기준 버전이 백업에 없습니다. 최신 폴더를 확인하세요.')


def backup(folder):
    private.check()
    versions = history(folder)
    if not versions:
        archive = folder / paths.BACKUP_ZIP
        if not archive.exists():
            private.pack(folder)
        versions = [archive_info(archive, '')]
        initial = True
    else:
        initial = False
        if local_version(versions) != len(versions):
            raise ValueError('이 PC가 최신 버전이 아닙니다. 미리보기와 복원을 먼저 실행하세요.')
        verify(folder, versions)
    prev = snapshot(versions)
    changed, parents, names = {}, set(), set()
    for p in private.files():
        name = p.relative_to(paths.top).as_posix()
        validate(name, parents)
        names.add(name)
        h = sha(p, name)
        if h != prev.get(name, (None,None))[1]:
            changed[name] = h
    missing = prev.keys() - names
    if missing:
        raise ValueError(f'이전 자료 {len(missing)}개가 없습니다. 삭제는 전파하지 않습니다. 새 폴더에 전체 백업하세요.')
    if initial and changed:
        raise ValueError('기존 ZIP과 현재 자료가 달라 자동 연결할 수 없습니다. 새 백업 폴더를 사용하세요.')
    if changed:
        if META in changed:
            with zipfile.ZipFile(folder / prev[META][0]) as z:
                if not (paths.top / META).read_bytes().startswith(z.read(META)):
                    raise ValueError('기존 학습 줄이 변경되었습니다. 백업을 중단합니다.')
        target = folder / f'변경_{len(versions):05d}.zip'
        if target.exists():
            raise ValueError('같은 번호의 ZIP이 있습니다. 백업 폴더를 확인하세요.')
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            part = Path(tmp) / target.name
            with zipfile.ZipFile(part,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for name in changed:
                    z.write(paths.top / name, name)
            v = archive_info(part, versions[-1]['sha256'])
            if v['changes'] != changed:
                raise ValueError('백업 중 파일이 바뀌었습니다. 작업을 멈추고 다시 시도하세요.')
            part.rename(target)
        versions.append(v)
    if initial or changed:
        save(folder / CATALOG, versions)
    remember(versions)
    print(f'버전 {len(versions)} · 변경 {len(changed)}개 · {folder}')


def restore(folder, versions, preview):
    n = local_version(versions)
    verify(folder, versions)
    before = snapshot(versions[:n])
    latest = snapshot(versions)
    parents, plan, conflicts = set(), {}, []
    for name,(archive,h) in latest.items():
        p = validate(name, parents)
        local = sha(p,name) if p.exists() else None
        if local == h:
            continue
        prior = before.get(name, (None,None))[1]
        if local is not None and local != prior:
            conflicts.append(name)
        elif local is None and prior is not None:
            conflicts.append(name)
        else:
            plan[name] = (archive,local)
    print(f'버전 {n} → {len(versions)} · 적용 {len(plan)}개 · 충돌 {len(conflicts)}개')
    if conflicts:
        raise ValueError('로컬 수정 또는 삭제가 있습니다. 변경 없이 중단합니다.\n'+'\n'.join(conflicts[:10]))
    if META in plan and (paths.top / META).exists():
        with zipfile.ZipFile(folder / latest[META][0]) as z:
            if not z.read(META).startswith((paths.top / META).read_bytes()):
                raise ValueError('기존 학습 줄이 바뀌므로 중단합니다.')
    if preview:
        for name in list(plan)[:15]:
            print(name)
        return
    with tempfile.TemporaryDirectory(dir=paths.top) as tmp:
        stage, old = Path(tmp)/'new', Path(tmp)/'old'
        for v in versions:
            src = folder / v['file']
            with zipfile.ZipFile(src) as z:
                for name in v['changes']:
                    if name not in plan or plan[name][0] != src.name:
                        continue
                    dest = stage / name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(name) as a, dest.open('xb') as b:
                        shutil.copyfileobj(a,b)
                    if sha(dest,name) != latest[name][1]:
                        raise ValueError(f'파일 검증 실패: {name}')
                    if name == SETTINGS and paths.SETTINGS.exists():
                        config = json.loads(dest.read_text('utf8'))
                        config['서버']['키'] = paths.private('서버')['키']
                        save(dest,config)
        applied = []
        try:
            for name,(_,previous) in plan.items():
                p = paths.top / name
                if (sha(p,name) if p.exists() else None) != previous:
                    raise ValueError(f'복원 중 변경된 파일: {name}')
                p.parent.mkdir(parents=True,exist_ok=True)
                if previous is not None:
                    (old/name).parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(p,old/name)
                os.replace(stage/name,p)
                applied.append(name)
            private.check()
            remember(versions)
        except BaseException:
            for name in reversed(applied):
                p = paths.top/name
                if (old/name).exists():
                    os.replace(old/name,p)
                else:
                    p.unlink()
            raise
    print('복원 완료')


def run(action,folder):
    if any(folder == d or d in folder.parents for d in paths.PRIVATE_DIRS):
        raise ValueError('백업 대상 밖의 폴더를 지정하세요.')
    if action == '백업':
        folder.mkdir(parents=True,exist_ok=True)
        lock = folder / '.backup.lock'
        lock.touch(exist_ok=False)
        try:
            backup(folder)
        finally:
            lock.unlink()
        return
    versions = history(folder)
    if not versions:
        raise ValueError('백업정보.json이 없습니다. 기존 단일 ZIP은 풀기를 사용하세요.')
    if action == '목록':
        for i,v in enumerate(versions,1):
            print(i,v['time'],v['file'],v['model'],v['rows'],'줄',len(v['changes']),'개',v['git'])
    else:
        restore(folder,versions,action=='미리보기')

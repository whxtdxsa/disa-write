"""Pack the files that are not in git, for another PC.

  python pack.py personal   -> dist/disa_personal.zip  (handwriting model and data; keep private)
  python pack.py base       -> dist/disa_base.zip      (base model, about 2.8 GB; needed once)
  python pack.py unpack FOLDER                          (used by setup_writer.ps1)
"""
import sys, zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
PERSONAL = ['runs/study/ref.safetensors', 'runs/study/vae_user.safetensors', 'dataset_v2', 'eval_hw8', 'pilot/reference.png']


def files(kind):
    if kind == 'base':
        return [p for p in (root / 'pilot').rglob('*') if p.is_file() and p.name != 'reference.png' and '__pycache__' not in p.parts]
    out = []
    for name in PERSONAL:
        p = root / name
        out += [q for q in p.rglob('*') if q.is_file()] if p.is_dir() else [p]
    return out


def pack(kind):
    (root / 'dist').mkdir(exist_ok=True)
    path = root / f'dist/disa_{kind}.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:
        for p in files(kind):
            z.write(p, p.relative_to(root).as_posix())
    print(path, len(files(kind)), 'files', round(path.stat().st_size / 2**20), 'MB')


def unpack(folder):
    for kind in ('base', 'personal'):
        path = Path(folder) / f'disa_{kind}.zip'
        if not path.exists():
            have = (root / ('pilot/model/model.safetensors' if kind == 'base' else PERSONAL[0])).exists()
            if have:
                print(kind, 'already in place')
                continue
            sys.exit(f'{path} not found')
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                target = (root / name).resolve()
                if root not in target.parents or name.split('/')[0] not in ('pilot', 'runs', 'dataset_v2', 'eval_hw8'):
                    sys.exit(f'unexpected file in {path.name}: {name}')
            z.extractall(root)  # checks CRC of every file
        print(kind, 'unpacked')


if __name__ == '__main__':
    unpack(sys.argv[2]) if sys.argv[1] == 'unpack' else pack(sys.argv[1])

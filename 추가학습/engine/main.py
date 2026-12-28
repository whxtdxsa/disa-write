"""  run start 이름 [--turn 90] [파일 ...]        새글씨/의 파일(또는 적은 파일)을 줄로 나눈다. --turn은 시계 방향으로 돌릴 각도
  run check 이름                              줄.json을 고친 뒤 그림과 확인표를 다시 만들고 검사한다
  run add 이름 물리|화학|태블릿|단어|기타     확인받은 줄을 데이터에 더한다
  run remove 이름                             마지막에 더한 것을 데이터에서 뺀다
  run train [모델이름]                        서버에서 지금 모델을 이어서 학습하고 비교까지 맡긴다
  run status 모델이름                         어디까지 됐는지 본다
  run compare 모델이름                        결과를 받아 지금 모델과 비교한다
  run adopt 모델이름                          기본 모델을 바꾼다(되돌릴 때도 같다)
  run drop 모델이름                           쓰지 않을 시험 모델을 지운다
  run list                                    데이터와 모델 목록"""
import base
import sys
from pathlib import Path


def main(a):
    if not a or a[0] not in ('start', 'check', 'add', 'remove', 'train', 'status', 'compare', 'adopt', 'drop', 'list'):
        sys.exit(__doc__)
    do, a = a[0], a[1:]
    if do not in ('train', 'list') and not a:
        sys.exit(__doc__)
    if do == 'start':
        import re
        import cut
        name, turn, files = a[0], 0, a[1:]
        if not re.fullmatch(r'[\w-]+', name):
            sys.exit('이름에는 글자, 숫자, -, _만 씁니다.')
        if '--turn' in files:
            k = files.index('--turn')
            turn, files = int(files[k + 1]), files[:k] + files[k + 2:]
        files = [next((q for q in (Path(f), base.IN / f) if q.is_file()), None) or sys.exit(f'파일이 없습니다: {f}') for f in files] or \
                sorted(p for p in base.IN.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.pdf', '.sdocx'))
        folder = base.JOBS / name
        if not files or folder.exists():
            sys.exit('새글씨 폴더가 비어 있습니다.' if not files else f'{folder}가 이미 있습니다. 다른 이름을 씁니다.')
        n = cut.start(files, folder, turn)
        print(f'파일 {len(files)}개에서 {n}줄을 찾았습니다.\n번호_*.png에서 줄이 맞게 잡혔는지 보고, {folder / "줄.json"}의 "글"을 채웁니다.')
    elif do in ('check', 'add', 'remove'):
        import data
        folder = base.JOBS / a[0]
        if do == 'remove':
            return data.remove(a[0])
        if not folder.exists():
            sys.exit(f'{folder}가 없습니다.')
        if do == 'add':
            if len(a) < 2 or a[1] not in data.KIND:
                sys.exit(f'종류를 적습니다: {", ".join(data.KIND)}')
            return data.add(folder, a[1])
        sys.exit(0 if data.check(folder) else 1)
    elif do == 'list':
        import data, learn
        print('데이터', len(data.read(data.META)), '줄')
        for b in data.history():
            print(f"  {b['이름']} · {b['종류']} · {b['처음']}~{b['끝']}번 · {b['날짜']}")
        m = learn.models()
        for k, r in m['모델'].items():
            print('모델', k, '← 지금 쓰는 모델' if k == m['지금'] else r.get('상태', ''))
    else:
        import learn
        if do == 'train':
            return learn.train(a[0] if a else None, int(a[1]) if len(a) > 1 else 1000)
        dict(status=learn.status, compare=learn.fetch, adopt=learn.adopt, drop=learn.drop)[do](a[0])


if __name__ == '__main__':
    main(sys.argv[1:])

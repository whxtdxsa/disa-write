"""Survey the original PDFs: pages, embedded images, vector paths, typed text."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import fitz

root = Path(__file__).resolve().parent
src = root / '원본데이터'
# Not the user's handwriting: lecture notes, solutions, other people's reports.
SKIP = ('일반물리학및실험', '강화학습', '02_강의자료', '03_과제문제', '출석인정', '공부', '수학 공부')


def survey(path):
    try:
        doc = fitz.open(path)
        n = len(doc)
        picks = sorted({0, n // 2, n - 1})
        chars = sum(len(doc[i].get_text()) for i in range(n))
        images = sum(len(doc[i].get_images()) for i in range(n))
        paths, kinds = 0, {}
        for i in picks:
            for d in doc[i].get_drawings():
                paths += 1
                kinds[d['type']] = kinds.get(d['type'], 0) + 1
        size = [round(x) for x in doc[0].rect.br]
        return dict(file=str(path.relative_to(src)), pages=n, size=size, chars=chars, images=images,
                    sampled=len(picks), paths=paths, kinds=kinds, producer=(doc.metadata or {}).get('producer', ''))
    except Exception as e:
        return dict(file=str(path.relative_to(src)), error=repr(e)[:150])


if __name__ == '__main__':
    files = [p for p in sorted(src.rglob('*.pdf')) if not any(s in str(p.relative_to(src)) for s in SKIP)]
    with ProcessPoolExecutor(6) as ex:
        out = list(ex.map(survey, files))
    (root / 'runs/study').mkdir(parents=True, exist_ok=True)
    (root / 'runs/study/survey.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    for r in out:
        name = Path(r['file']).name[:44]
        print(name, '|', r.get('error') or f"p{r['pages']} {r['size']} chars{r['chars']} img{r['images']} paths{r['paths']}/{r['sampled']}p {r['kinds']} {r['producer'][:22]}")

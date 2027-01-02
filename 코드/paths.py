"""Where everything lies. The same code runs in this project folder and on the GPU server, which keeps its flat layout.

  project                       server
  코드/                         .                     this file and the programs
  모델/기본                     pilot                 base model
  모델/NAME.safetensors         runs/study            trained adapters, vae_user
  모델/비교                     runs/study/improve/fast, judge_fast   test pictures and scores
  데이터/학습                   data/train            the one training set (DISA_DATA picks an older one)
  데이터/검증/hw8, phys         data/eval_*           never trained on
  데이터/단어, 획               data/new_words        single words, pen strokes for symbols
"""
import os
from pathlib import Path

code = Path(__file__).resolve().parent
top = code.parent
HOME = code.name == '코드'  # a fresh checkout has no private directories yet
if HOME:
    BACKUP_STATE = top / '.개인자료버전.json'
    BACKUP_ZIP = '손글씨_개인자료.zip'
    SERVER_ENGINE = top / '손글씨변환/engine'
    SETTINGS = top / '손글씨변환/설정.json'
    PRIVATE_DIRS = tuple(top / name for name in (
        '데이터', '문서', '모델/비교', '손글씨변환/저장고', '손글씨변환/입력',
        '손글씨변환/작업', '손글씨변환/완성', '추가학습/새글씨', '추가학습/작업'))
    BASE, MODELS, TESTS, REAL = top / '모델/기본', top / '모델', top / '모델/비교', top / '모델/비교'
    HW8, PHYS, WORDS, GLYPHS, DOCS = top / '데이터/검증/hw8', top / '데이터/검증/phys', top / '데이터/단어', top / '데이터/획', top / '보관/실험/doc'
else:
    BASE, MODELS, TESTS, REAL = code / 'pilot', code / 'runs/study', code / 'runs/study/improve/fast', code / 'runs/study/judge_fast'
    HW8, PHYS, WORDS, GLYPHS, DOCS = code / 'data/eval_hw8', code / 'data/eval_phys', code / 'data/new_words', code / 'data/glyphs', code / 'runs/doc'


def train():
    """Folder with metadata.jsonl and the line pictures. Rows are only ever added at the end, so row numbers stay valid."""
    name = os.environ.get('DISA_DATA')
    if name:
        return (top / '보관/예전데이터' if HOME else code / 'data') / name / 'train'
    return top / '데이터/학습' if HOME else code / 'data/train'


def private(key):
    """Name, student number, server: only in 설정.json, which is never in git."""
    import json
    return json.loads(SETTINGS.read_text(encoding='utf8'))[key]

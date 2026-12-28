"""Folders. The programs are in 코드/, the model and the training data in 모델/ and 데이터/ beside this folder."""
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
work = here.parent
root = work.parent / '코드'
sys.path[:0] = [str(root), str(root / 'tools')]
JOBS, DONE, BANK, IN = work / '작업', work / '완성', work / '저장고', work / '입력'
import paths
for d in (JOBS, DONE, BANK, IN):
    d.mkdir(exist_ok=True)

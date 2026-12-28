"""Folders of 추가학습; the programs are in 코드/."""
import sys
from pathlib import Path

work = Path(__file__).resolve().parent.parent
top = work.parent
sys.path[:0] = [str(top / '코드'), str(top / '코드/tools'), str(top / '손글씨변환/engine')]
JOBS, IN = work / '작업', work / '새글씨'
LOG = top / '데이터/기록.json'
for d in (JOBS, IN):
    d.mkdir(exist_ok=True)

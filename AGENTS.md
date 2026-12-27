# Disa Write 노트북 인수인계 · 2026-12-27

이 폴더가 프로젝트 루트다. 사용자와 한국어로 소통한다. 사용자는 RTX 3050 Ti 4GB 노트북에서 개인화 LoRA 학습을 이어가고 싶어 한다. 현재 단계는 CUDA 설치와 첫 GPU 학습 테스트다. 이 문서는 작업 배경이며 현재 사용자의 요청을 우선한다.

## 목표와 판단 근거

최종 목표는 문서를 받아 답안을 작성하고 표와 레이아웃을 보존하면서 사용자의 손글씨로 채운 PDF를 만드는 것이다. 먼저 글자 정확도와 개인 필체 재현을 개선한다. 획의 생략·연결, 기울기, 글자 간격과 불규칙성을 중요하게 본다. PDF 자동 작성과 ChatGPT 연동은 남아 있다.

- 기존 PC의 프로젝트는 C:\Work\disa-write에 있다. Ryzen AI 9 HX 370, Radeon 890M에서 CUDA 없이 실험했다. 노트북에서는 현재 폴더 기준 상대 경로를 쓴다.
- Eruku Korean 약 0.7B 모델을 사용했다. 첫 생성 문장은 ‘전압을 측정하였다.’다. KV 캐시 적용 후 CFG와 참조 영역을 비교했다. 선택한 조건은 CFG 1.30, 참조 ‘옥살산 이온의 몰 수는’, seed 42, T5 출력 배율 1/32다. 참조 자르기는 test_lora.py에서 확인한다.
- 기존 PC의 pilot/hw9_best/index.html 기준 CPU FP32로 HW9 10구간 생성에 로딩 포함 139.4초가 걸렸다. NFC 정규화 후 공백을 제외한 편집거리 합 24 / 201자, CER 11.9%, 완전 일치 3/10이다. 문맥을 참고한 1인 육안 판독이므로 불확실성이 있다.
- 실제 필기와 생성본의 평균 가로세로비는 각각 10.5와 16.0, 잉크 점유율은 11.9%와 9.5%였다. 생성본에서 획이 분리되고 글자 간격이 넓어 개인화를 시도한다. 수치와 화학식은 별도 확인한다.

## 패키지 현황

- pilot/model, pilot/HERIUN, pilot/google, pilot/google-t5 및 revision.txt에 모델과 설정이 있다. pilot/reference.png는 사용자 필체다. 설치 후 학습은 로컬 파일을 사용한다.
- dataset_v1/train/metadata.jsonl과 PNG 196행이 학습 데이터다. 화학 HW1~7에서 114행, 플래너 67행, 기타 노트 15행을 선별하고 중복과 직접 식별자를 걸렀다. 전사는 독립 이중 검수 전이다. dataset_v1/review.html에서 대조할 수 있다. 개인 자료는 비공개로 관리한다.
- HW8은 검증용, HW9는 최종 평가용으로 분리한다. 원본 PDF, HW8·9 평가 자료와 기존 생성 스크립트는 이 ZIP에 없다. GPU 학습 테스트에는 필요 없다.
- 기존 PC에서 CPU 대체 테스트로 5회 업데이트와 어댑터 저장·재로딩에 성공했다. 스크립트 내부 측정 17.19초다. 노트북 CUDA 설치, 실제 최대 VRAM, GPU 속도 및 개인화 품질은 아직 미확인이다.

## 다음 세션에서 사용자가 작업 재개를 요청하면

먼저 runs와 .venv가 있는지 살펴 이미 끝낸 단계를 반복하지 않는다. Windows PowerShell에서 아래 명령을 한 단계씩 실행한다. 더블클릭용 CMD에는 pause가 있으므로 Codex에서는 아래 명령이 편리하다.

1. 전원 연결과 NVIDIA 드라이버 상태를 확인한다. nvidia-smi로 GPU 이름과 여유 VRAM을 기록한다. 설치에는 인터넷이 필요하다. README.md와 setup.ps1을 읽는다. 설치가 필요하면 다음을 실행한다.

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1

   Python 가상환경, PyTorch CUDA 12.6 빌드와 의존성을 설치하고 check_gpu.py로 BF16 역전파를 확인한다. 기존 환경이면 .\.venv\Scripts\python.exe .\check_gpu.py 로 확인한다. 드라이버 설치는 포함되지 않는다.

2. 02_TEST.cmd에 해당하는 5행 테스트를 실행한다.

    .\.venv\Scripts\python.exe -u .\test_lora.py

   배치 1, 디코더 BF16, self/cross attention Q와 V에 LoRA rank 8, alpha 16을 적용한다. FP32 학습 파라미터 1,572,864개, AdamW 학습률 1e-4, 그래디언트 체크포인팅을 사용한다. VAE와 텍스트 인코더는 CPU에 둔다. PyTorch 할당 상한은 총량 82%와 3200MiB 중 작은 값이다. 전체 장치 사용량은 이보다 클 수 있다.

3. PASS cuda 5 updates와 runs/<실행시각>/metrics.jsonl을 확인한다. 단계별 loss, grad, seconds, peak_allocated_MiB, peak_reserved_MiB를 요약한다. CUDA 메모리 부족 시 GPU 사용 앱을 닫은 뒤 04_LOW.cmd에 해당하는 다음 명령으로 짧은 3행을 시도한다. 긴 행의 실패 원인을 해결하고 5행을 재시도한다.

    .\.venv\Scripts\python.exe -u .\test_lora.py --low

4. 5행이 통과하면 소요 시간과 여유 메모리를 보고한다. 전체 1에포크 학습을 진행할 때는 03_EPOCH.cmd 또는 아래 명령을 쓴다. 매 실행은 기본 모델에서 새로 시작한다. 중간 재개 기능은 없고 마지막에 adapter.safetensors를 저장한다.

    .\.venv\Scripts\python.exe -u .\test_lora.py --epoch

5. 학습 성공과 필체 개선은 따로 판단한다. 저장 형식은 test_lora.py 전용이다. 동일한 LoRA 모듈과 키로 가중치를 읽는 생성 코드를 구현한다. 기존 PC의 pilot/trial.py 및 관련 생성 코드, pilot/hw9.json, pilot/hw9_best와 HW8 검증 자료를 확보한다. 기존 trial.py는 CPU를 강제하므로 장치 설정을 확인한다. HW8로 조건을 정하고 HW9 10구간에서 기본 모델과 개인화 모델을 동일 조건으로 비교한다. CER, 완전 일치 수, 획 연결·기울기·간격과 실제 필기 대조표를 사용자에게 보여준다. 평가 데이터는 학습에 섞지 않는다.

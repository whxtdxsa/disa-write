# Disa Write • RTX 3050 Ti 4GB

Windows x64에서 NVIDIA 노트북 드라이버를 업데이트하고 전원 어댑터를 연결하세요. 설치 시 인터넷과 약 15GB 이상의 여유 공간을 권장합니다. 개인 필체가 들어 있으므로 비공개로 보관하세요.

1. ZIP 전체를 C:\ 아래에 풀고 C:\DisaWrite3050 폴더를 엽니다.
2. 01_SETUP.cmd를 실행합니다. Python 3.11~3.13 x64를 찾지 못하면 python.org에서 서명을 확인한 3.12.10을 사용자 계정에 설치합니다. 가상환경 생성, 파일 검증, CUDA 12.6용 PyTorch 설치 및 GPU 역전파 검사를 진행합니다. 드라이버는 별도로 설치하세요. DLL 오류 시 Microsoft Visual C++ 2015–2022 x64 재배포 패키지를 확인하세요.
3. PASS 후 02_TEST.cmd를 실행합니다. 짧은 행부터 긴 행까지 5회 업데이트하고 저장 파일을 다시 읽어 검증합니다. CUDA 메모리 오류가 나면 GPU 사용 앱을 닫고 04_LOW.cmd로 짧은 3행을 확인하세요.
4. 5회 테스트가 통과하면 선택적으로 03_EPOCH.cmd로 196행을 한 번 학습합니다. 매번 기본 모델에서 새로 시작합니다.

runs 하위 실행별 폴더에 metrics.jsonl과 adapter.safetensors를 저장합니다. peak_reserved_MiB는 PyTorch 예약량입니다. 드라이버 등 전체 VRAM 사용량은 더 클 수 있습니다. 배치 1, 디코더 BF16, 체크포인팅, Q/V LoRA rank 8, alpha 16, FP32 AdamW를 적용합니다. 인코더와 VAE는 CPU에 둡니다. PASS는 학습 동작과 저장 검증 결과입니다. 필체 품질은 별도 평가가 필요합니다. 어댑터는 test_lora.py 전용 형식이며 PEFT나 기존 생성기에 바로 로드할 수 없습니다.

모델과 구성 파일 출처
- https://huggingface.co/HERIUN/eruku_korean (Apache 2.0, pilot/model 및 revision.txt 참조)
- https://huggingface.co/HERIUN/emuru_vae_korean
- https://huggingface.co/google/byt5-small
- https://huggingface.co/google-t5/t5-large
- https://pytorch.org/get-started/previous-versions/

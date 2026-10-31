# 한국 수어 인식과 키포인트 전처리

손 좌표를 이용한 단방향 수어 단어 인식 프로젝트입니다.
기존 웹캠 인식 예제와 로컬에서 사용하던 JSON 키포인트 전처리 코드를 함께 보관합니다.

## 빠른 시작: 키포인트 전처리

저장소를 받은 뒤 다음 디렉터리에서 실행합니다. Python 3.10 이상이 필요합니다.

```bash
cd cap/sign-language-translation
python -m venv .venv
```

Windows PowerShell에서는 `.venv\Scripts\Activate.ps1`, macOS/Linux에서는 `source .venv/bin/activate`로 환경을 활성화합니다.

```bash
python -m pip install -r requirements.txt
python tools/keypoints.py --help
```

한 시퀀스 폴더의 JSON을 NPY로 변환합니다.

```bash
python tools/keypoints.py convert data/keypoints/NIA_SL_WORD1520_REAL01_R data/sequences/sequence_01.npy
```

기본값은 앞 30프레임, 원본 해상도 1920×1080, 오른손 21개 점의 `(x, y)`입니다.
프레임 파일명은 숫자를 인식해 정렬합니다. 예를 들어 `frame_2.json`이 `frame_10.json`보다 먼저 옵니다.
해상도나 길이가 다르면 `--width`, `--height`, `--frames`를 지정합니다.

여러 폴더를 처리하거나 촬영 방향을 선택할 수 있습니다.

```bash
python tools/keypoints.py batch data/keypoints data/sequences --view F
python tools/keypoints.py inspect data/sequences
```

`--view`는 `ALL`, `F`, `R`, `L`, `U`, `D`를 지원합니다. 배치 처리는 입력 바로 아래의 `NIA_SL_WORD*` 폴더를 탐색합니다.
프레임 수 부족, 잘못된 좌표, 여러 사람의 모호한 입력, NaN·Inf를 검사합니다.
출력은 `float32`이며 기존 파일을 덮어쓰지 않습니다. 배치에서 실패한 폴더는 JSON 보고서에 표시하고 종료 코드 1을 반환합니다.
`inspect`는 숫자형 NPY를 읽으며 pickle 형식을 허용하지 않습니다.

## 기존 웹캠·모델 예제

| 파일 | 역할 |
|---|---|
| `prepare_dataset.py` | 웹캠·영상에서 손 좌표를 수집하고 어휘별 pickle 파일 생성 |
| `sign_language_training.py` | 프레임별 63차원 좌표를 이용한 TensorFlow 분류기 학습 |
| `real_time_inference.py` | 웹캠의 첫 번째 손을 이용한 실시간 추론 |
| `flask_api_server.py` | 인식 결과를 제공하는 Flask API |
| `1_mediapipe_basics.py` | 기본 손 추적 예제 |
| `2_mediapipe_advanced.py` | 거리·각도·손 모양 등 응용 예제 모음 |
| `3_mediapipe_cheatsheet.py` | MediaPipe 사용 참고 코드 |

이 예제들은 MediaPipe의 `mp.solutions.hands` API와 OpenCV, TensorFlow, scikit-learn, Matplotlib, Seaborn, Flask, Flask-CORS를 사용합니다.
전처리용 `requirements.txt`에는 NumPy만 포함되어 있으므로, 예제를 실행할 때는 해당 라이브러리와 기존 API를 지원하는 호환 환경을 별도로 준비합니다.
실행 순서와 필요한 모델 파일은 [웹캠·API 실행 안내](docs/DEMO.md)에 있습니다.

## 입력 형식

기존 예제는 한 프레임의 63개 `(x, y, z)` 좌표를 사용합니다.
전처리 도구는 30프레임의 오른손 `(x, y)` 좌표를 사용해 `(30, 42)`를 만듭니다.
시퀀스를 기존 프레임 분류기에 바로 입력하는 연결은 구현하지 않았습니다.
[데이터 형식 안내](docs/DATA_FORMATS.md)에 두 흐름과 추가로 필요한 작업을 정리했습니다.

## 테스트와 확인 범위

```bash
python -m unittest discover -s tests -v
```

새 전처리 도구는 Python 3.12.14, NumPy 2.3.5에서 합성 입력으로 검증했습니다.
정규화, 프레임 순서, 입력 오류, 촬영 방향 필터, 덮어쓰기 방지와 NPY 검사를 확인합니다.
웹캠 연결, 전체 모델 학습, Jetson 실행 및 인식 정확도는 이번 정리 작업의 실행 검증 범위에 포함하지 않습니다.

## 자료 구성

로컬 원본 스크립트 5개는 `references/keypoint_prototypes/`에 내용 변경 없이 보관했습니다.
당시의 경로 설정을 사용하는 참고 코드입니다. 일반적인 변환과 검사는 `tools/keypoints.py`를 사용합니다.
원본 파일별 해시는 [소스 명세](references/keypoint_prototypes/SOURCE_MANIFEST.json)에 있습니다.

공식 원천 데이터, 실제 샘플 NPY, 학습된 모델, 녹음, 분석 환경과 대용량 압축파일은 포함하지 않습니다.
로컬에 있던 AIHub 배포 모델과 설명 자료는 별도 참고 자료로 유지합니다.

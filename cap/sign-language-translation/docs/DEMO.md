# 기존 웹캠·API 예제 실행 순서

`cap/sign-language-translation`을 작업 디렉터리로 사용합니다.
아래 명령은 기존 예제의 호출 순서이며, 카메라와 학습 데이터 및 호환 라이브러리 환경이 필요합니다.
키포인트 변환용 NumPy 환경과 별도로 구성합니다.

## 1. 데이터 수집

```bash
python prepare_dataset.py
```

메뉴에서 웹캠 촬영 또는 영상 파일 추출을 선택합니다.
어휘별로 `dataset/<어휘>/frame_*.pkl`을 생성합니다.
프레임별 손 좌표를 저장하는 흐름이며, 어휘 목록과 촬영 설정은 해당 파일에서 확인할 수 있습니다.

## 2. 모델 학습

```bash
python sign_language_training.py
```

여러 어휘에 대한 학습·검증·테스트 분할이 가능한 양의 데이터가 필요합니다.
학습 후 같은 작업 디렉터리에 다음 파일을 생성합니다.

- `sign_language_model.h5`: TensorFlow 분류 모델
- `scaler.pkl`: 좌표 전처리 도구
- `word_to_idx.json`: 어휘와 클래스 인덱스 매핑

## 3. 실시간 인식

```bash
python real_time_inference.py
```

위의 세 학습 결과 파일을 같은 작업 디렉터리에 둡니다.
기본 카메라 인덱스는 0이며 첫 번째 손의 좌표를 사용합니다. 종료 키는 `q`입니다.

## 4. Flask API

```bash
python flask_api_server.py
```

제공하는 경로는 다음과 같습니다.

| 경로 | 용도 |
|---|---|
| `GET /api/health` | 서버 상태 |
| `GET /api/words` | 어휘 목록 |
| `POST /api/predict` | 한 프레임의 21개 `(x, y, z)` 좌표로 예측 |
| `POST /api/batch_predict` | 여러 프레임 요청 처리 |

포트와 서버 시작 옵션은 `flask_api_server.py`의 마지막 실행 블록에 있습니다.
NPY `(30, 42)` 시퀀스를 위 API에 직접 보내는 기능은 구현되어 있지 않습니다.

## 환경 확인 범위

기존 예제는 MediaPipe의 `mp.solutions.hands` API를 사용합니다.
설치할 버전이 이 API를 지원하는지 확인하고 OpenCV·TensorFlow 등과 맞는 별도 환경을 준비해야 합니다.
이번에 실행 검증한 경로는 NumPy 기반 전처리·검사 도구와 해당 테스트입니다.

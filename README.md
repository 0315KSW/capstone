# 수어 인식 캡스톤

웹캠의 손 좌표를 이용해 수어 단어를 인식하고 화면과 API로 출력하는 단방향 수어 인식 프로젝트입니다.
의료 관련 어휘를 활용하는 시스템 개발을 목표로 합니다.

[프로젝트 실행 안내](cap/sign-language-translation/README.md)

| 구성 | 내용 |
|---|---|
| `cap/sign-language-translation/` | 기존 MediaPipe·TensorFlow 수집, 학습, 실시간 추론, Flask API 예제 |
| `cap/sign-language-translation/tools/keypoints.py` | JSON 키포인트 → NPY 시퀀스 변환 및 검사 |
| `cap/sign-language-translation/references/keypoint_prototypes/` | 로컬에서 사용하던 원본 전처리·검사 스크립트 5개 |
| `cap/sign-language-translation/docs/` | 입력 형식, 실행 순서, 자료 포함 범위 |
| `cap/sign-language-translation/tests/` | 합성 입력을 이용한 전처리 검증 |

기존 프레임 분류 예제는 63차원 손 좌표를 사용하고, 추가된 전처리 도구는 `(30, 42)` 시퀀스를 만듭니다.
입력 형식과 모델 연결 조건은 [데이터 형식 안내](cap/sign-language-translation/docs/DATA_FORMATS.md)를 참고하세요.

소스와 실행 설명을 보관합니다. 실제 학습 데이터, 학습된 가중치, 녹음, 개인 분석 자료는 포함하지 않습니다.

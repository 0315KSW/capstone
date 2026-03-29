"""
한국 수어 인식 시스템 - 완전 가이드
===================================

이 문서는 프로젝트의 전체 과정을 단계별로 설명합니다.

📌 프로젝트 개요:
   한국 수어 영상에서 손 좌표를 추출하여 딥러닝 모델로 학습하고,
   웹캠에서 실시간으로 수어를 인식합니다.

📁 프로젝트 구조:
   project/
   ├── prepare_dataset.py           (1단계: 데이터 수집)
   ├── sign_language_training.py    (2단계: 모델 학습)
   ├── real_time_inference.py       (3단계: 실시간 인식)
   ├── flask_api_server.py          (4단계: API 서버)
   └── README.md                    (이 파일)
"""

print("""
╔══════════════════════════════════════════════════════════╗
║   한국 수어 인식 시스템 - 실행 가이드                      ║
║   Sign Language Recognition System                       ║
╚══════════════════════════════════════════════════════════╝
""")

print("""
═══════════════════════════════════════════════════════════════
1단계: 필수 라이브러리 설치
═══════════════════════════════════════════════════════════════

다음 명령어로 필요한 라이브러리를 설치하세요:

$ pip install --break-system-packages mediapipe
$ pip install --break-system-packages opencv-python
$ pip install --break-system-packages tensorflow
$ pip install --break-system-packages scikit-learn
$ pip install --break-system-packages matplotlib
$ pip install --break-system-packages seaborn
$ pip install --break-system-packages flask
$ pip install --break-system-packages flask-cors
$ pip install --break-system-packages numpy

한 번에 설치:
$ pip install --break-system-packages mediapipe opencv-python tensorflow scikit-learn matplotlib seaborn flask flask-cors numpy

✅ 설치 완료 확인:
$ python -c "import tensorflow; print(tensorflow.__version__)"
""")

print("""
═══════════════════════════════════════════════════════════════
2단계: 데이터 수집 (1~2주)
═══════════════════════════════════════════════════════════════

목표: 50개 어휘 × 100프레임 = 5,000개 데이터 수집

실행:
$ python prepare_dataset.py

메뉴 선택:
┌────────────────────────────────────┐
│ 1. 웹캠으로 실시간 촬영             │
│    → 웹캠 앞에서 각 수어를 하며     │
│      프레임이 자동 저장됨           │
│                                    │
│ 2. 영상 파일에서 추출              │
│    → MP4, AVI 등 영상 파일에서     │
│      자동으로 프레임 추출           │
│                                    │
│ 3. 데이터셋 통계 보기              │
│    → 수집된 데이터 현황 확인        │
│                                    │
│ 4. 종료                           │
└────────────────────────────────────┘

💡 팁:
   • 밝은 환경에서 촬영 (얼굴과 손이 명확해야 함)
   • 흰색 배경 사용 (손과 배경 구분)
   • 한 어휘당 최소 100개 프레임
   • 다양한 각도와 거리에서 촬영
   • 같은 손가락 모양이어도 다양한 이미지

📊 결과:
   dataset/
   ├── 안녕/
   │   ├── frame_001.pkl
   │   ├── frame_002.pkl
   │   └── ... (100개)
   ├── 감사/
   │   └── ... (100개)
   └── ... (50개 어휘)
""")

print("""
═══════════════════════════════════════════════════════════════
3단계: 모델 학습 (1주, CPU 기준 1~2시간)
═══════════════════════════════════════════════════════════════

목표: 90% 이상의 정확도 달성

실행:
$ python sign_language_training.py

과정:
┌─────────────────────────────────────┐
│ [1단계] 데이터 로드                  │
│   ├─ dataset/ 폴더의 pickle 파일 로드│
│   └─ 5,000개 프레임 로드 (1~2분)    │
│                                     │
│ [2단계] 데이터 전처리                │
│   ├─ 정규화 (StandardScaler)       │
│   ├─ 학습/테스트 분할 (80/20)      │
│   └─ 검증 데이터 분할 (20/80)      │
│                                     │
│ [3단계] 모델 구축                    │
│   ├─ 입력층: 63 (손가락 21개 × 3)  │
│   ├─ 은닉층: 256 → 128 → 64 → 32  │
│   └─ 출력층: 50 (어휘 개수)        │
│                                     │
│ [4단계] 모델 학습                    │
│   ├─ 최대 200 에포크                │
│   ├─ 배치 크기: 32                  │
│   ├─ Early Stopping (15 patience)   │
│   └─ Learning Rate Reduction        │
│                                     │
│ [5단계] 모델 평가                    │
│   ├─ 정확도 계산                    │
│   ├─ F1-Score 계산                  │
│   └─ 혼동 행렬 생성                 │
│                                     │
│ [6단계] 결과 저장                    │
│   ├─ sign_language_model.h5         │
│   ├─ scaler.pkl                     │
│   ├─ word_to_idx.json               │
│   ├─ training_history.png           │
│   └─ confusion_matrix.png           │
└─────────────────────────────────────┘

📊 결과 파일:
   • sign_language_model.h5   - 학습된 신경망 모델
   • scaler.pkl               - 데이터 정규화 파라미터
   • word_to_idx.json         - 어휘 ↔ 인덱스 맵핑
   • model_report.json        - 성능 보고서
   • training_history.png     - 손실/정확도 곡선
   • confusion_matrix.png     - 클래스별 성능 혼동 행렬

⚠️ 정확도가 낮으면:
   • 데이터 확인: 라벨 오류 있는지 확인
   • 데이터 추가: 각 어휘당 200~300프레임으로 증가
   • 모델 조정: 은닉층 크기 증가 (256 → 512)
   • 에포크 증가: 200 → 300
""")

print("""
═══════════════════════════════════════════════════════════════
4단계: 실시간 인식 테스트 (즉시 확인 가능)
═══════════════════════════════════════════════════════════════

목표: 웹캠에서 실시간으로 수어 인식

실행:
$ python real_time_inference.py

화면 표시:
┌──────────────────────────────────────┐
│                                      │
│         🎥 웹캠 피드                 │
│                                      │
│   ┌────────────────────────────────┐ │
│   │                                │ │
│   │   손이 여기에 표시됨            │ │
│   │   (초록색 골격)                 │ │
│   │                                │ │
│   └────────────────────────────────┘ │
│                                      │
│   인식된 수어: 안녕                  │
│   신뢰도: ████████░░ 95.2%          │
│   FPS: 25.3                         │
│                                      │
└──────────────────────────────────────┘

조작:
   • q: 종료
   • s: 스크린샷 저장

💡 성능:
   • FPS: 20~30 (정상)
   • 지연: 100ms 이내
   • 정확도: 모델 학습 정확도와 비슷

⚠️ 손이 인식되지 않으면:
   • 밝기 확인: 손과 얼굴이 명확해야 함
   • 거리 확인: 카메라에서 1~2미터 거리
   • 배경 확인: 복잡한 배경은 인식 저하
   • 손 위치: 화면 중앙에 위치
""")

print("""
═══════════════════════════════════════════════════════════════
5단계: API 서버 실행 (UI팀 통합용)
═══════════════════════════════════════════════════════════════

목표: HTTP API로 모델 서빙

실행:
$ python flask_api_server.py

서버 정보:
   주소: http://localhost:5000
   포트: 5000
   호스트: 0.0.0.0 (모든 인터페이스)

사용 가능한 엔드포인트:

1️⃣ GET /
   → 서버 정보 및 사용 가능한 API 목록

   요청:
   curl http://localhost:5000

   응답:
   {
       "name": "Sign Language Recognition API",
       "version": "1.0.0",
       "endpoints": { ... }
   }

2️⃣ GET /api/health
   → 서버 상태 확인

   요청:
   curl http://localhost:5000/api/health

   응답:
   {
       "status": "ok",
       "model": "Sign Language Recognition",
       "num_classes": 50
   }

3️⃣ GET /api/words
   → 사용 가능한 모든 수어 단어 조회

   요청:
   curl http://localhost:5000/api/words

   응답:
   {
       "num_words": 50,
       "words": ["안녕", "감사", "사랑", ...]
   }

4️⃣ POST /api/predict
   → 손 좌표로 수어 인식 (핵심 API)

   요청:
   curl -X POST http://localhost:5000/api/predict \\
        -H "Content-Type: application/json" \\
        -d '{
            "landmarks": [
                [0.5, 0.4, 0.1],  # 손가락 1 (x, y, z)
                [0.51, 0.41, 0.2], # 손가락 2
                ... (총 21개)
            ]
        }'

   응답:
   {
       "success": true,
       "predicted_word": "안녕",
       "confidence": 0.95,
       "top_3_predictions": [
           {"word": "안녕", "confidence": 0.95},
           {"word": "감사", "confidence": 0.03},
           {"word": "사랑", "confidence": 0.01}
       ]
   }

5️⃣ POST /api/batch_predict
   → 여러 손 좌표를 한 번에 처리

   요청:
   curl -X POST http://localhost:5000/api/batch_predict \\
        -H "Content-Type: application/json" \\
        -d '{
            "batch": [
                {"landmarks": [...]},
                {"landmarks": [...]},
                ...
            ]
        }'

6️⃣ GET /api/model_info
   → 모델 정보 및 성능 조회

   요청:
   curl http://localhost:5000/api/model_info

💡 Python에서 API 사용:
   import requests
   import json
   
   # 손 좌표 데이터
   landmarks = [[0.5, 0.4, 0.1], [0.51, 0.41, 0.2], ...]
   
   # API 호출
   response = requests.post('http://localhost:5000/api/predict',
                           json={'landmarks': landmarks})
   
   result = response.json()
   print(f"인식된 수어: {result['predicted_word']}")
   print(f"신뢰도: {result['confidence']:.2f}")

⚠️ 주의:
   • 서버를 실행한 후 API 호출
   • CORS 활성화 (웹에서 접근 가능)
   • 프로덕션 환경에서는 debug=False 권장
""")

print("""
═══════════════════════════════════════════════════════════════
6단계: 팀 통합 (UI/DB팀과 협력)
═══════════════════════════════════════════════════════════════

당신 (2번: AI/인식) → 다른 팀원들과 통합

1. 1번 팀원 (시스템 설계)
   제공할 정보:
   • API 명세서 (flask_api_server.py 참고)
   • 입력/출력 포맷
   • 에러 처리 방식

2. 3번 팀원 (UI/UX 디자인)
   제공할 정보:
   • MediaPipe 손 인식 정확도
   • 실시간 처리 속도 (FPS)
   • 신뢰도 표시 범위 (0~1)

3. 4번 팀원 (데이터 관리)
   제공할 정보:
   • 데이터셋 구조 (dataset/ 폴더)
   • 어휘 맵 (word_to_idx.json)
   • 프레임 포맷 (pickle, 63차원)

통합 아키텍처:
   
   웹브라우저 (3번)
        ↓
   Flask API (당신)
        ↓
   TensorFlow 모델 (당신)
        ↓
   데이터베이스 (4번)
""")

print("""
═══════════════════════════════════════════════════════════════
7단계: 캡스톤 발표 준비
═══════════════════════════════════════════════════════════════

발표 자료 준비:

1. 기술 스택
   • MediaPipe Hands: 손 인식
   • TensorFlow/Keras: 딥러닝
   • Flask: API 서버
   • OpenCV: 영상 처리

2. 성능 지표 (training_history.png, confusion_matrix.png)
   • 정확도: __% (목표: 90%)
   • F1-Score: __
   • 처리 속도: __ FPS

3. 데모
   • 실시간 웹캠 인식 시연
   • API 호출 테스트
   • 웹 인터페이스 (UI팀이 준비)

4. 기여도
   • 데이터셋 수집: 50개 어휘 × 100프레임
   • 모델 개발: 높은 정확도 달성
   • 실시간 처리 최적화
   • API 구현: UI팀과 통합

5. 의의
   • 청각장애인을 위한 기술
   • 실제 사용 가능한 시스템
   • 한국 수어 자동 번역의 첫걸음
""")

print("""
═══════════════════════════════════════════════════════════════
트러블슈팅
═══════════════════════════════════════════════════════════════

❌ 문제: MediaPipe 설치 오류
   해결: pip install --break-system-packages mediapipe

❌ 문제: 웹캠이 인식되지 않음
   해결: cv2.VideoCapture(0 또는 1 또는 2) 시도

❌ 문제: 손이 인식되지 않음
   해결: 
   • 밝기 확인
   • 카메라 거리 조정 (1~2미터)
   • min_detection_confidence 낮추기 (0.7 → 0.5)

❌ 문제: 정확도가 60% 이하
   해결:
   • 더 많은 데이터 수집 (각 어휘 200개 프레임)
   • 모델 크기 증가
   • 하이퍼파라미터 조정

❌ 문제: 느린 처리 속도 (FPS < 10)
   해결:
   • CPU 최적화: 프레임 크기 감소
   • GPU 사용 (CUDA 설치 필요)
   • 모델 경량화

❌ 문제: API가 느림
   해결:
   • 배치 처리 사용 (/api/batch_predict)
   • 스레딩 활성화 (이미 기본값)
   • 모델 경량화
""")

print("""
═══════════════════════════════════════════════════════════════
추가 자료 및 참고
═══════════════════════════════════════════════════════════════

📚 공식 문서:
   • MediaPipe: https://developers.google.com/mediapipe
   • TensorFlow: https://www.tensorflow.org
   • OpenCV: https://opencv.org
   • Flask: https://flask.palletsprojects.com

🇰🇷 한국 수어 자료:
   • 국립국어원 한국수어사전
   • 한국농아협회 영상 자료
   • YouTube 수어 학습 채널

📝 논문 및 연구:
   • "Real-time Gesture Recognition for ASL using Deep Learning"
   • "Sign Language Recognition using Deep Learning"
   • "Hand Pose Estimation with MediaPipe"

💡 개선 방향:
   1. 양손 동시 인식
   2. 문장 단위 번역 (LSTM 사용)
   3. 실시간 음성 출력 (TTS)
   4. 앱 배포 (iOS/Android)
   5. 더 많은 어휘 (100~500개)
""")

print("""
═══════════════════════════════════════════════════════════════
체크리스트
═══════════════════════════════════════════════════════════════

□ 1주차 (1단계: 데이터 수집)
   □ 라이브러리 설치
   □ prepare_dataset.py 실행
   □ 50개 어휘 × 100프레임 수집

□ 2주차 (2단계: 모델 학습)
   □ sign_language_training.py 실행
   □ 모델 학습 완료
   □ 90% 이상 정확도 달성

□ 3주차 (3단계: 실시간 테스트 + API)
   □ real_time_inference.py 테스트
   □ flask_api_server.py 실행
   □ API 엔드포인트 테스트

□ 4주차 (4단계: 팀 통합 + 최적화)
   □ 1번팀원과 협력 (시스템 설계)
   □ 3번팀원과 협력 (UI 통합)
   □ 4번팀원과 협력 (데이터)
   □ 발표 자료 준비

═══════════════════════════════════════════════════════════════
✅ 완료! 이제 프로젝트를 시작하세요!
═══════════════════════════════════════════════════════════════
""")

# 간단한 테스트 명령어
print("""
빠른 시작 명령어:

1. 데이터셋 준비:
   $ python prepare_dataset.py

2. 모델 학습:
   $ python sign_language_training.py

3. 실시간 테스트:
   $ python real_time_inference.py

4. API 서버 시작:
   $ python flask_api_server.py

💡 모든 스크립트는 같은 폴더에 있어야 합니다.
""")

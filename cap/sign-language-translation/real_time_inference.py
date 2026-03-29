"""
실시간 수어 인식 스크립트
========================
학습된 모델을 사용해서 웹캠에서 실시간으로 수어를 인식합니다.

실행 방법:
    python real_time_inference.py

종료 방법:
    'q' 키를 누르면 종료됩니다.
"""

import cv2
import numpy as np
import pickle
import json
import time
import mediapipe as mp
import tensorflow as tf
from collections import deque

print("=" * 60)
print("실시간 수어 인식 시작")
print("=" * 60)

# ============================================================================
# 1단계: 모델 및 전처리 도구 로드
# ============================================================================

print("\n[로드 중] 모델과 관련 파일들을 불러오고 있습니다...")

try:
    # 모델 로드
    model = tf.keras.models.load_model('sign_language_model.h5')
    print("✅ 모델 로드 완료: sign_language_model.h5")
    
    # 정규화 도구 로드
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✅ 정규화 도구 로드 완료: scaler.pkl")
    
    # 어휘 맵 로드
    with open('word_to_idx.json', 'r', encoding='utf-8') as f:
        word_to_idx = json.load(f)
    idx_to_word = {v: k for k, v in word_to_idx.items()}
    print(f"✅ 어휘 맵 로드 완료: {len(word_to_idx)}개 어휘")

except FileNotFoundError as e:
    print(f"❌ 오류: {e}")
    print("\n먼저 sign_language_training.py를 실행해주세요!")
    exit(1)

# ============================================================================
# 2단계: MediaPipe 초기화
# ============================================================================

print("\n[초기화 중] MediaPipe Hands를 초기화하고 있습니다...")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

print("✅ MediaPipe 초기화 완료")

# ============================================================================
# 3단계: 웹캠 설정
# ============================================================================

print("\n[웹캠] 카메라를 연결하고 있습니다...")

cap = cv2.VideoCapture(0)

# 웹캠 해상도 설정 (선택사항)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("❌ 웹캠을 찾을 수 없습니다!")
    exit(1)

print("✅ 웹캠 연결 완료")

# ============================================================================
# 4단계: 실시간 추론 루프
# ============================================================================

print("\n[시작] 'q' 키를 눌러 종료합니다...")
print("=" * 60 + "\n")

# FPS 계산용 변수
fps_deque = deque(maxlen=30)
prev_time = time.time()
frame_count = 0

# 부드러운 예측을 위한 버퍼 (최근 5개 예측 저장)
prediction_buffer = deque(maxlen=5)

while cap.isOpened():
    ret, frame = cap.read()
    
    if not ret:
        print("⚠️ 프레임을 읽을 수 없습니다.")
        break
    
    # 프레임 크기 확인 (처리 속도 향상)
    frame_height, frame_width, _ = frame.shape
    
    # BGR → RGB 변환
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # MediaPipe로 손 인식
    results = hands.process(frame_rgb)
    
    # 예측 결과 저장
    prediction_result = None
    confidence = 0
    
    if results.multi_hand_landmarks:
        # 첫 번째 손만 처리 (양손은 나중에 지원)
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # 손 좌표 추출
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y, lm.z])
        
        landmarks_array = np.array(landmarks).flatten()
        
        # 길이 검증 (63차원)
        if len(landmarks_array) == 63:
            # 정규화
            landmarks_scaled = scaler.transform([landmarks_array])
            
            # 모델로 예측
            prediction = model.predict(landmarks_scaled, verbose=0)
            predicted_idx = np.argmax(prediction)
            confidence = prediction[0][predicted_idx]
            predicted_word = idx_to_word[predicted_idx]
            
            # 버퍼에 추가 (부드러운 예측)
            prediction_buffer.append((predicted_word, confidence))
            
            # 버퍼에서 가장 많이 나온 예측 사용
            words_in_buffer = [p[0] for p in prediction_buffer]
            from collections import Counter
            most_common_word = Counter(words_in_buffer).most_common(1)[0][0]
            
            # 신뢰도는 현재 프레임 사용
            prediction_result = (most_common_word, confidence)
        
        # 화면에 손 그리기
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
        )
    
    # ========================================================================
    # 화면에 정보 표시
    # ========================================================================
    
    # 배경 패널 (텍스트 가독성)
    panel_height = 100
    cv2.rectangle(frame, (0, 0), (frame_width, panel_height), 
                  (30, 30, 30), -1)  # 어두운 배경
    
    # 제목
    cv2.putText(frame, 'Sign Language Recognition', (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # 인식 결과
    if prediction_result:
        predicted_word, confidence = prediction_result
        
        # 신뢰도에 따라 색상 변경
        if confidence > 0.8:
            color = (0, 255, 0)  # 녹색 (높음)
        elif confidence > 0.6:
            color = (0, 255, 255)  # 노랑 (중간)
        else:
            color = (0, 0, 255)  # 빨강 (낮음)
        
        # 인식된 수어 표시
        cv2.putText(frame, f'Word: {predicted_word}', (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # 신뢰도 바 그리기
        bar_width = 300
        bar_height = 20
        bar_x, bar_y = frame_width - bar_width - 10, 40
        
        # 배경
        cv2.rectangle(frame, (bar_x, bar_y),
                     (bar_x + bar_width, bar_y + bar_height),
                     (100, 100, 100), -1)
        
        # 진행도
        filled_width = int(bar_width * confidence)
        cv2.rectangle(frame, (bar_x, bar_y),
                     (bar_x + filled_width, bar_y + bar_height),
                     color, -1)
        
        # 텍스트
        cv2.putText(frame, f'Confidence: {confidence*100:.1f}%',
                   (bar_x, bar_y + 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    else:
        cv2.putText(frame, 'No hand detected', (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    # FPS 계산 및 표시
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    fps_deque.append(fps)
    avg_fps = np.mean(fps_deque)
    
    cv2.putText(frame, f'FPS: {avg_fps:.1f}', (frame_width - 150, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # 프레임 수 표시
    cv2.putText(frame, f'Frame: {frame_count}', (frame_width - 150, 70),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    
    # 하단 정보
    info_y = frame_height - 30
    cv2.putText(frame, 'Press q to quit | Available words: ' + ', '.join(list(word_to_idx.keys())[:5]) + '...',
               (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # 화면 표시
    cv2.imshow('Sign Language Recognition', frame)
    
    # 키 입력 처리
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        print("\n✅ 종료합니다...")
        break
    elif key == ord('s'):
        # 's' 키로 스크린샷 저장
        filename = f'sign_recognition_{frame_count}.png'
        cv2.imwrite(filename, frame)
        print(f"📸 스크린샷 저장: {filename}")
    
    frame_count += 1

# ============================================================================
# 종료 및 정리
# ============================================================================

print("\n" + "=" * 60)
print(f"✅ 처리 완료!")
print(f"   총 {frame_count}개 프레임 처리됨")
print(f"   평균 FPS: {avg_fps:.1f}")
print("=" * 60)

cap.release()
cv2.destroyAllWindows()
hands.close()

print("\n👋 프로그램을 종료합니다.")

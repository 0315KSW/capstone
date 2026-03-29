"""
MediaPipe 심화 예제
===================

1. 손 포즈 인식
2. 특정 손가락 감지
3. 손 제스처 분류
4. 손가락 거리 계산
"""

import cv2
import mediapipe as mp
import numpy as np
import math

print("=" * 70)
print("MediaPipe 심화 예제")
print("=" * 70)

# ============================================================================
# 예제 1: 손 포즈 분석 (어느 손인지, 뒤집혔는지 등)
# ============================================================================

print("\n[예제 1] 손 포즈 분석\n")

code1 = """
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks, hand_info in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            # 손 정보
            hand_label = hand_info.classification[0].label  # 'Right' 또는 'Left'
            confidence = hand_info.classification[0].score
            
            # 화면에 표시
            h, w, _ = frame.shape
            x = int(hand_landmarks.landmark[0].x * w)
            y = int(hand_landmarks.landmark[0].y * h)
            
            text = f"{hand_label} ({confidence:.2f})"
            cv2.putText(frame, text, (x, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # 손 그리기
            mp_drawing.draw_landmarks(frame, hand_landmarks, 
                                     mp_hands.HAND_CONNECTIONS)
    
    cv2.imshow('Hand Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""

print(code1)

# ============================================================================
# 예제 2: 특정 손가락 감지 (예: 엄지손가락과 검지손가락 거리)
# ============================================================================

print("\n[예제 2] 손가락 사이 거리 계산\n")

code2 = """
import cv2
import mediapipe as mp
import numpy as np
import math

def calculate_distance(point1, point2):
    '''두 점 사이의 거리 계산'''
    return math.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # 엄지손가락 끝 (포인트 4)
            thumb_tip = hand_landmarks.landmark[4]
            
            # 검지손가락 끝 (포인트 8)
            index_tip = hand_landmarks.landmark[8]
            
            # 거리 계산
            distance = calculate_distance(thumb_tip, index_tip)
            
            # 화면에 표시
            h, w, _ = frame.shape
            thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
            index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)
            
            # 선 그리기
            cv2.line(frame, (thumb_x, thumb_y), (index_x, index_y), 
                    (0, 255, 0), 2)
            
            # 텍스트
            cv2.putText(frame, f"Distance: {distance:.2f}", 
                       (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 255, 0), 2)
            
            # 손 그리기
            mp_drawing.draw_landmarks(frame, hand_landmarks, 
                                     mp_hands.HAND_CONNECTIONS)
    
    cv2.imshow('Hand Landmarks', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""

print(code2)

# ============================================================================
# 예제 3: 간단한 손 제스처 인식 (예: 펼친 손 vs 주먹)
# ============================================================================

print("\n[예제 3] 손 제스처 분류\n")

code3 = """
import cv2
import mediapipe as mp
import numpy as np
import math

def is_hand_open(hand_landmarks):
    '''손이 펼쳐져 있는지 판단'''
    
    # 손목에서 각 손가락 끝까지의 거리 계산
    wrist = hand_landmarks.landmark[0]
    
    distances = []
    finger_tips = [4, 8, 12, 16, 20]  # 5개 손가락 끝
    
    for tip_idx in finger_tips:
        tip = hand_landmarks.landmark[tip_idx]
        distance = math.sqrt(
            (wrist.x - tip.x)**2 + 
            (wrist.y - tip.y)**2
        )
        distances.append(distance)
    
    # 평균 거리
    avg_distance = np.mean(distances)
    
    # 거리가 크면 펼쳐진 손, 작으면 주먹
    if avg_distance > 0.3:
        return "OPEN HAND", avg_distance
    else:
        return "FIST", avg_distance

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            gesture, distance = is_hand_open(hand_landmarks)
            
            # 화면에 표시
            color = (0, 255, 0) if gesture == "OPEN HAND" else (0, 0, 255)
            cv2.putText(frame, f"{gesture} ({distance:.2f})", 
                       (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       1.5, color, 2)
            
            # 손 그리기
            mp_drawing.draw_landmarks(frame, hand_landmarks, 
                                     mp_hands.HAND_CONNECTIONS)
    
    cv2.imshow('Gesture Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""

print(code3)

# ============================================================================
# 예제 4: 손 좌표 저장 (수어 데이터 수집)
# ============================================================================

print("\n[예제 4] 손 좌표 저장 (pickle)\n")

code4 = """
import cv2
import mediapipe as mp
import numpy as np
import pickle
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# 저장 폴더
save_dir = "hand_data"
os.makedirs(save_dir, exist_ok=True)

frame_count = 0
recording = False

print("'c' 키: 녹화 시작/중지")
print("'q' 키: 종료")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    # 배경
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (w, 80), (30, 30, 30), -1)
    
    if recording:
        status = "REC"
        status_color = (0, 0, 255)
    else:
        status = "READY"
        status_color = (100, 100, 100)
    
    cv2.putText(frame, f"{status} - Frames: {frame_count}", 
               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            
            if recording:
                # 좌표 추출
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append([lm.x, lm.y, lm.z])
                
                # pickle으로 저장
                filename = os.path.join(save_dir, f"frame_{frame_count:04d}.pkl")
                with open(filename, 'wb') as f:
                    pickle.dump(landmarks, f)
                
                frame_count += 1
            
            # 손 그리기
            mp_drawing.draw_landmarks(frame, hand_landmarks, 
                                     mp_hands.HAND_CONNECTIONS)
    
    cv2.imshow('Hand Recording', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):
        recording = not recording
        if recording:
            print("🔴 녹화 시작")
        else:
            print(f"⏹️ 녹화 중지 ({frame_count}개 프레임)")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print(f"✅ 완료! {frame_count}개 프레임 저장됨")
print(f"저장 위치: {os.path.abspath(save_dir)}")
"""

print(code4)

# ============================================================================
# 예제 5: 손가락 각도 계산 (고급)
# ============================================================================

print("\n[예제 5] 손가락 각도 계산\n")

code5 = """
import cv2
import mediapipe as mp
import math

def calculate_angle(point1, point2, point3):
    '''3점을 사용해서 각도 계산'''
    
    # 벡터 계산
    v1 = (point1.x - point2.x, point1.y - point2.y)
    v2 = (point3.x - point2.x, point3.y - point2.y)
    
    # 내적과 크기 계산
    dot_product = v1[0] * v2[0] + v1[1] * v2[1]
    magnitude1 = math.sqrt(v1[0]**2 + v1[1]**2)
    magnitude2 = math.sqrt(v2[0]**2 + v2[1]**2)
    
    # 각도 계산 (라디안)
    if magnitude1 == 0 or magnitude2 == 0:
        return 0
    
    cos_angle = dot_product / (magnitude1 * magnitude2)
    cos_angle = max(-1, min(1, cos_angle))  # -1 ~ 1로 제한
    angle = math.acos(cos_angle)
    
    # 도(degree)로 변환
    return math.degrees(angle)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            
            # 예: 검지손가락의 각도
            # MCP(5) - PIP(6) - DIP(7)
            angle = calculate_angle(
                hand_landmarks.landmark[5],
                hand_landmarks.landmark[6],
                hand_landmarks.landmark[7]
            )
            
            cv2.putText(frame, f"Index Finger Angle: {angle:.1f}°", 
                       (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 255, 0), 2)
            
            mp_drawing.draw_landmarks(frame, hand_landmarks, 
                                     mp_hands.HAND_CONNECTIONS)
    
    cv2.imshow('Hand Angles', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""

print(code5)

print("\n" + "=" * 70)
print("💡 팁: 위 예제들을 복사해서 실행해보세요!")
print("=" * 70)

print("""
추가 학습 자료:

📚 공식 튜토리얼:
   https://developers.google.com/mediapipe/solutions/vision/hand_landmarker

🎥 YouTube:
   "MediaPipe Hands Tutorial"
   "Hand Detection with MediaPipe"

📖 GitHub 예제:
   https://github.com/google/mediapipe
   
💬 커뮤니티:
   Stack Overflow (mediapipe 태그)
   Reddit r/MachineLearning
""")

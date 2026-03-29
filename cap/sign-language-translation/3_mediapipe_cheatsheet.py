"""
MediaPipe Hands 빠른 참고서 (Cheat Sheet)
=========================================
자주 쓰는 코드를 빠르게 복사해서 쓸 수 있도록 정리
"""

print("""
╔══════════════════════════════════════════════════════════════╗
║           MediaPipe Hands 빠른 참고서                         ║
╚══════════════════════════════════════════════════════════════╝
""")

# ============================================================================
# 1. 임포트
# ============================================================================

print("""
[1단계] 임포트
────────────────────────────────────────────────────────────

import cv2
import mediapipe as mp
import numpy as np
import math

# 약자 정의
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
""")

# ============================================================================
# 2. 초기화
# ============================================================================

print("""
[2단계] Hands 객체 생성
────────────────────────────────────────────────────────────

# 기본 설정 (추천)
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# 빠른 처리 (FPS 중시)
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.3
)

# 정확한 처리 (정확도 중시)
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.9,
    min_tracking_confidence=0.7
)
""")

# ============================================================================
# 3. 웹캠
# ============================================================================

print("""
[3단계] 웹캠 열기
────────────────────────────────────────────────────────────

# 기본
cap = cv2.VideoCapture(0)

# 다른 카메라 사용
cap = cv2.VideoCapture(1)  # 두 번째 카메라
cap = cv2.VideoCapture(2)  # 세 번째 카메라

# 웹캠 설정
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# 웹캠 체크
if not cap.isOpened():
    print("웹캠 오류")
    exit(1)
""")

# ============================================================================
# 4. 메인 루프
# ============================================================================

print("""
[4단계] 메인 루프
────────────────────────────────────────────────────────────

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # RGB 변환
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 손 인식 (핵심!)
    results = hands.process(frame_rgb)
    
    # 화면 표시
    cv2.imshow('MediaPipe', frame)
    
    # 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
""")

# ============================================================================
# 5. 결과 처리
# ============================================================================

print("""
[5단계] 결과 처리 (가장 중요!)
────────────────────────────────────────────────────────────

# results의 구조:
results.multi_hand_landmarks      # 여러 손의 포인트 좌표
results.multi_handedness          # 손 정보 (Left/Right)
results.multi_hand_world_landmarks # 월드 좌표 (선택)

────────────────────────────────────────────────────────────

[5-1] 손이 감지되었는지 확인
if results.multi_hand_landmarks:
    print(f"손 감지됨: {len(results.multi_hand_landmarks)}개")
else:
    print("손이 없음")

[5-2] 각 손 처리 (양손 가능)
if results.multi_hand_landmarks:
    for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
        print(f"손 {hand_idx}: {len(hand_landmarks.landmark)}개 포인트")

[5-3] 손 정보 (Left/Right)
if results.multi_hand_landmarks:
    for hand_info in results.multi_handedness:
        hand_label = hand_info.classification[0].label  # 'Left' 또는 'Right'
        confidence = hand_info.classification[0].score  # 신뢰도 (0~1)
        print(f"{hand_label} 손 (신뢰도: {confidence:.2f})")

[5-4] 특정 포인트 접근
if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
        # 엄지손가락 끝 (포인트 4)
        thumb_tip = hand_landmarks.landmark[4]
        print(f"x={thumb_tip.x}, y={thumb_tip.y}, z={thumb_tip.z}")

[5-5] 모든 포인트 추출 (numpy 배열)
if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
        landmarks_list = []
        for lm in hand_landmarks.landmark:
            landmarks_list.append([lm.x, lm.y, lm.z])
        
        landmarks_array = np.array(landmarks_list)  # (21, 3) 모양
        print(f"포인트 배열: {landmarks_array.shape}")
""")

# ============================================================================
# 6. 그리기
# ============================================================================

print("""
[6단계] 화면에 그리기
────────────────────────────────────────────────────────────

[6-1] 손 골격 그리기 (추천)
if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

[6-2] 스타일 커스터마이징
if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )

[6-3] 특정 포인트만 그리기
h, w, _ = frame.shape
if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
        # 포인트 4 (엄지손가락 끝) 그리기
        point = hand_landmarks.landmark[4]
        x, y = int(point.x * w), int(point.y * h)
        cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

[6-4] 선 그리기 (두 포인트 연결)
h, w, _ = frame.shape
if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
        point1 = hand_landmarks.landmark[4]  # 엄지손가락 끝
        point2 = hand_landmarks.landmark[8]  # 검지손가락 끝
        
        x1, y1 = int(point1.x * w), int(point1.y * h)
        x2, y2 = int(point2.x * w), int(point2.y * h)
        
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

[6-5] 텍스트 표시
cv2.putText(
    frame,
    'Text Here',
    (50, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.5,
    (0, 255, 0),
    2
)
""")

# ============================================================================
# 7. 손가락 포인트 색인
# ============================================================================

print("""
[7단계] 손가락 포인트 색인 (21개)
────────────────────────────────────────────────────────────

        0: 손목 (WRIST)
        
        1-4: 엄지손가락
            1: CMC
            2: MCP
            3: IP
            4: TIP (끝)
        
        5-8: 검지손가락
            5: MCP
            6: PIP
            7: DIP
            8: TIP (끝)
        
        9-12: 중지손가락
            9: MCP
            10: PIP
            11: DIP
            12: TIP (끝)
        
        13-16: 약지손가락
            13: MCP
            14: PIP
            15: DIP
            16: TIP (끝)
        
        17-20: 새끼손가락
            17: MCP
            18: PIP
            19: DIP
            20: TIP (끝)

빠른 참고:
  손가락 끝: 4, 8, 12, 16, 20
  손목: 0
  
접근:
  hand_landmarks.landmark[4]  # 엄지손가락 끝
  hand_landmarks.landmark[8]  # 검지손가락 끝
""")

# ============================================================================
# 8. 좌표 시스템
# ============================================================================

print("""
[8단계] 좌표 시스템
────────────────────────────────────────────────────────────

정규화 좌표 (0 ~ 1):
  point.x: 0 (왼쪽) ~ 1 (오른쪽)
  point.y: 0 (위) ~ 1 (아래)
  point.z: 0 (가까움) ~ 음수 (멀어짐)

픽셀 좌표로 변환:
  h, w, _ = frame.shape
  pixel_x = int(point.x * w)
  pixel_y = int(point.y * h)

예제:
  h, w, _ = frame.shape
  for lm in hand_landmarks.landmark:
      x = int(lm.x * w)
      y = int(lm.y * h)
      cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
""")

# ============================================================================
# 9. 유틸리티 함수
# ============================================================================

print("""
[9단계] 자주 쓰는 함수들
────────────────────────────────────────────────────────────

[9-1] 두 점 사이 거리
def distance(p1, p2):
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

[9-2] 각도 계산
def angle(p1, p2, p3):
    v1 = (p1.x - p2.x, p1.y - p2.y)
    v2 = (p3.x - p2.x, p3.y - p2.y)
    cos = (v1[0]*v2[0] + v1[1]*v2[1]) / (
        np.sqrt(v1[0]**2 + v1[1]**2) * 
        np.sqrt(v2[0]**2 + v2[1]**2)
    )
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

[9-3] 포인트를 배열로
def landmarks_to_array(hand_landmarks):
    return np.array([[lm.x, lm.y, lm.z] 
                     for lm in hand_landmarks.landmark])

[9-4] 손가락이 펼쳐졌는지 확인
def is_finger_extended(hand_landmarks, finger_tip_idx):
    tip = hand_landmarks.landmark[finger_tip_idx]
    pip = hand_landmarks.landmark[finger_tip_idx - 1]
    return tip.y < pip.y  # 끝이 관절보다 위에 있으면 펼침

[9-5] 손 무게중심
def hand_center(hand_landmarks):
    points = np.array([[lm.x, lm.y] 
                       for lm in hand_landmarks.landmark])
    return points.mean(axis=0)
""")

# ============================================================================
# 10. 일반적인 패턴
# ============================================================================

print("""
[10단계] 일반적인 코드 패턴
────────────────────────────────────────────────────────────

[패턴 1] 기본 인식
────────────────────
import cv2
import mediapipe as mp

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
            mp_drawing.draw_landmarks(frame, hand_landmarks,
                                     mp_hands.HAND_CONNECTIONS)
    
    cv2.imshow('Hand Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

────────────────────

[패턴 2] 포인트 추출
────────────────────
if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y, lm.z])
        
        # landmarks는 (21, 3) 크기의 배열
        # 이제 머신러닝 모델에 입력 가능!

────────────────────

[패턴 3] 제스처 인식
────────────────────
if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
        # 손가락 끝 5개 추출
        tips = [hand_landmarks.landmark[i] 
                for i in [4, 8, 12, 16, 20]]
        
        # 각 손가락의 높이 확인
        extended = [tip.y < hand_landmarks.landmark[i-1].y 
                   for i, tip in enumerate(tips)]
        
        # extended = [True, False, True, ...]
        # 어떤 손가락이 펼쳐졌는지 알 수 있음

────────────────────

[패턴 4] 저장
────────────────────
import pickle

if results.multi_hand_landmarks:
    for hand_landmarks in results.multi_hand_landmarks:
        landmarks = [[lm.x, lm.y, lm.z] 
                    for lm in hand_landmarks.landmark]
        
        with open('hand_data.pkl', 'wb') as f:
            pickle.dump(landmarks, f)
""")

# ============================================================================
# 11. 문제 해결
# ============================================================================

print("""
[11단계] 문제 해결 (FAQ)
────────────────────────────────────────────────────────────

Q1: 손이 인식되지 않음
A: • 조명 개선 (밝게)
   • 손과 배경 색상 대비
   • min_detection_confidence 낮추기 (0.5로)
   • 카메라 거리 조정 (1~2미터)

Q2: 인식은 되는데 흔들림
A: • min_tracking_confidence 높이기
   • 저주파 필터 적용
   • 최근 5개 프레임 평균내기

Q3: 너무 느림 (FPS 낮음)
A: • max_num_hands를 1로
   • model_complexity를 0으로
   • 프레임 해상도 낮추기
   • GPU 사용

Q4: 메모리 누수
A: • hands.close() 호출
   • cap.release() 호출
   • while 루프 확인

Q5: 오른손/왼손 헷갈림
A: hand_info.classification[0].label 확인
   ('Right' 또는 'Left')

Q6: 좌표 범위를 모르겠음
A: • x, y: 0 ~ 1 (정규화)
   • 픽셀로 변환: x * width, y * height
   • z: 0이 가까움, 음수가 멀어짐
""")

print("\n" + "=" * 70)
print("📚 추가 학습")
print("=" * 70)
print("""
공식 문서: https://developers.google.com/mediapipe
GitHub: https://github.com/google/mediapipe
YouTube: "MediaPipe Tutorial"
""")

"""
MediaPipe Hands 완전 가이드
===========================

MediaPipe는 Google이 만든 머신러닝 프레임워크
손 인식, 포즈 인식, 얼굴 인식 등을 쉽게 할 수 있음

공식 문서: https://developers.google.com/mediapipe/solutions/vision/hand_landmarker
"""

import cv2
import mediapipe as mp
import numpy as np

print("=" * 70)
print("MediaPipe Hands 기본 튜토리얼")
print("=" * 70)

# ============================================================================
# 1️⃣ 기본 설정
# ============================================================================

print("\n[Step 1] MediaPipe 초기화\n")

# MediaPipe에서 손 관련 모듈 불러오기
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

print("""
MediaPipe 구조:
└─ mp.solutions
   ├─ hands (손 인식)
   ├─ pose (전신 포즈)
   ├─ face_detection (얼굴 감지)
   └─ drawing_utils (그리기 도구)

우리가 쓸 것:
✓ mp_hands = 손 인식 모델
✓ mp_drawing = 그리기 도구
""")

# ============================================================================
# 2️⃣ Hands 객체 생성 (가장 중요!)
# ============================================================================

print("\n[Step 2] Hands 객체 생성\n")

hands = mp_hands.Hands(
    static_image_mode=False,           # 동영상/실시간 모드 (False)
    max_num_hands=2,                   # 최대 인식 손 개수 (1~2)
    model_complexity=1,                # 모델 정확도 (0=lite/빠름, 1=full/정확)
    min_detection_confidence=0.5,      # 손 감지 신뢰도 (0~1, 낮을수록 민감)
    min_tracking_confidence=0.5        # 손 추적 신뢰도 (0~1)
)

print("""
파라미터 설명:

1. static_image_mode (기본값: False)
   - False: 동영상/실시간 처리 (우리가 쓸 것)
   - True: 정적 이미지만 처리 (한 장씩)
   
2. max_num_hands (기본값: 2)
   - 1: 한 손만 인식 (빠름)
   - 2: 양손 인식 (기본)
   - 숫자가 작을수록 빠름
   
3. model_complexity (기본값: 1)
   - 0: lite 모델 (빠르지만 덜 정확)
   - 1: full 모델 (느리지만 더 정확)
   
4. min_detection_confidence (기본값: 0.5)
   - 손을 "감지"하는 신뢰도
   - 0.7 이상 추천 (오인식 줄이기)
   
5. min_tracking_confidence (기본값: 0.5)
   - 손을 "추적"하는 신뢰도
   - 0.5 정도면 충분
""")

# ============================================================================
# 3️⃣ 웹캠 열기
# ============================================================================

print("\n[Step 3] 웹캠 연결\n")

cap = cv2.VideoCapture(0)  # 0 = 기본 카메라 (1, 2, ... 다른 카메라)

if not cap.isOpened():
    print("❌ 웹캠을 찾을 수 없습니다!")
    exit(1)

print("✅ 웹캠 연결 성공")

# 웹캠 설정 (선택사항)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)   # 너비
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)   # 높이
cap.set(cv2.CAP_PROP_FPS, 30)             # FPS

print("""
웹캠 설정:
✓ 해상도: 1280x720
✓ FPS: 30
✓ (선택사항) 이 설정들은 카메라 성능에 따라 다를 수 있음
""")

# ============================================================================
# 4️⃣ 메인 루프 (가장 중요!)
# ============================================================================

print("\n[Step 4] 실시간 손 인식 시작\n")
print("💡 'q' 키를 누르면 종료됩니다\n")

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    
    if not ret:
        print("❌ 프레임을 읽을 수 없습니다")
        break
    
    # ====================================================================
    # 4-1. BGR을 RGB로 변환 (MediaPipe는 RGB 사용)
    # ====================================================================
    
    frame_height, frame_width, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # ====================================================================
    # 4-2. 손 인식 (핵심!)
    # ====================================================================
    
    results = hands.process(frame_rgb)
    
    # ====================================================================
    # 4-3. 결과 처리
    # ====================================================================
    
    if results.multi_hand_landmarks:  # 손이 감지되면
        
        # 📌 여러 손 처리 (양손 가능)
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            
            # 손이 오른손인지 왼손인지
            hand_info = results.multi_handedness[hand_idx]
            hand_label = hand_info.classification[0].label  # 'Right' 또는 'Left'
            confidence = hand_info.classification[0].score
            
            # ------- 손가락 정보 추출 -------
            
            print(f"\n프레임 {frame_count}:")
            print(f"  손: {hand_label} (신뢰도: {confidence:.2f})")
            print(f"  포인트 수: {len(hand_landmarks.landmark)}")
            
            # 각 손가락 포인트 출력 (처음 3개만)
            for point_idx in range(min(3, len(hand_landmarks.landmark))):
                lm = hand_landmarks.landmark[point_idx]
                print(f"    포인트 {point_idx}: x={lm.x:.3f}, y={lm.y:.3f}, z={lm.z:.3f}")
            
            # ------- 화면에 그리기 -------
            
            mp_drawing.draw_landmarks(
                frame,                              # 그릴 이미지
                hand_landmarks,                     # 손 포인트들
                mp_hands.HAND_CONNECTIONS,          # 연결선 정보
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
    
    else:
        print(f"프레임 {frame_count}: 손 감지 안 됨")
    
    # ====================================================================
    # 4-4. 정보 표시 및 화면 출력
    # ====================================================================
    
    # 텍스트 추가
    cv2.putText(
        frame,
        f"Frame: {frame_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )
    
    # 화면 표시
    cv2.imshow('MediaPipe Hands', frame)
    
    # ====================================================================
    # 4-5. 키 입력 처리
    # ====================================================================
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):  # 'q' 키로 종료
        print("\n✅ 프로그램 종료")
        break
    elif key == ord('s'):  # 's' 키로 스크린샷 저장
        filename = f'hand_detection_{frame_count}.png'
        cv2.imwrite(filename, frame)
        print(f"📸 저장됨: {filename}")
    
    frame_count += 1

# ============================================================================
# 5️⃣ 정리
# ============================================================================

cap.release()
cv2.destroyAllWindows()
hands.close()

print("\n" + "=" * 70)
print("프로그램 종료")
print("=" * 70)

# ============================================================================
# 🔍 손가락 포인트 설명 (21개 포인트)
# ============================================================================

print("""
📍 손가락 21개 포인트 설명:

손목 (1개):
  0: WRIST (손목)

손가락1 (4개) - 엄지손가락:
  1: THUMB_CMC
  2: THUMB_MCP
  3: THUMB_IP
  4: THUMB_TIP (엄지손가락 끝)

손가락2 (4개) - 검지손가락:
  5: INDEX_FINGER_MCP
  6: INDEX_FINGER_PIP
  7: INDEX_FINGER_DIP
  8: INDEX_FINGER_TIP (검지손가락 끝)

손가락3 (4개) - 중지손가락:
  9: MIDDLE_FINGER_MCP
  10: MIDDLE_FINGER_PIP
  11: MIDDLE_FINGER_DIP
  12: MIDDLE_FINGER_TIP (중지손가락 끝)

손가락4 (4개) - 약지손가락:
  13: RING_FINGER_MCP
  14: RING_FINGER_PIP
  15: RING_FINGER_DIP
  16: RING_FINGER_TIP (약지손가락 끝)

손가락5 (4개) - 새끼손가락:
  17: PINKY_MCP
  18: PINKY_PIP
  19: PINKY_DIP
  20: PINKY_TIP (새끼손가락 끝)

좌표 설명:
  x: 수평 좌표 (0 = 왼쪽, 1 = 오른쪽)
  y: 수직 좌표 (0 = 위쪽, 1 = 아래쪽)
  z: 깊이 (0 = 가까움, 음수 = 멀어짐)

예: hand_landmarks.landmark[8].x
    → 검지손가락 끝의 X 좌표
""")

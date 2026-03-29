"""
수어 데이터 수집 및 전처리 스크립트
===================================
웹캠으로 수어를 촬영하거나 영상 파일에서 프레임을 추출해서
pickle 형식의 손 좌표 데이터를 만듭니다.

실행 방법:
    python prepare_dataset.py

메뉴:
    1. 웹캠으로 실시간 촬영
    2. 영상 파일에서 추출
    3. YouTube 영상 다운로드
"""

import os
import cv2
import pickle
import numpy as np
import mediapipe as mp
import json
from pathlib import Path
from collections import defaultdict

print("=" * 60)
print("수어 데이터 수집 및 전처리")
print("=" * 60)

# ============================================================================
# MediaPipe 초기화
# ============================================================================

print("\n[초기화] MediaPipe Hands를 설정하고 있습니다...")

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
# 유틸리티 함수
# ============================================================================

def create_dataset_structure(dataset_dir='dataset', sign_words=None):
    """데이터셋 폴더 구조 생성"""
    
    if sign_words is None:
        sign_words = [
            # 인사
            "안녕", "감사", "미안", "환영",
            # 감정
            "기쁘다", "슬프다", "화나다", "피곤하다",
            # 행동
            "먹다", "마시다", "자다", "걷다", "뛰다",
            # 신체
            "손", "발", "눈", "코", "입", "귀",
            # 음식
            "밥", "물", "커피", "과자", "사과",
            # 사물
            "책", "펜", "휴대폰", "컴퓨터", "선글라스",
            # 시간
            "어제", "오늘", "내일", "아침", "저녁",
            # 기타
            "사랑", "도움", "좋다", "싫다", "모르다"
        ]
    
    os.makedirs(dataset_dir, exist_ok=True)
    
    for word in sign_words:
        word_dir = os.path.join(dataset_dir, word)
        os.makedirs(word_dir, exist_ok=True)
    
    print(f"\n✅ 데이터셋 폴더 구조 생성 완료!")
    print(f"   위치: {os.path.abspath(dataset_dir)}")
    print(f"   어휘: {len(sign_words)}개")
    
    return sign_words


def extract_landmarks_from_frame(frame):
    """프레임에서 손 좌표 추출"""
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        landmarks = []
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                landmarks.append([lm.x, lm.y, lm.z])
        
        return landmarks if landmarks else None
    
    return None


def record_from_webcam(sign_words):
    """웹캠으로 실시간 수어 촬영"""
    
    print("\n" + "=" * 60)
    print("웹캠으로 수어 촬영")
    print("=" * 60)
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ 웹캠을 찾을 수 없습니다!")
        return
    
    print("\n✅ 웹캠 연결 완료")
    print("👉 메뉴:")
    print("   1. 모든 어휘 순서대로 촬영")
    print("   2. 특정 어휘만 촬영")
    print("   3. 종료")
    
    choice = input("\n선택: ").strip()
    
    if choice == '3':
        cap.release()
        return
    
    if choice == '1':
        words_to_record = sign_words
    elif choice == '2':
        print(f"\n사용 가능한 어휘: {', '.join(sign_words)}")
        word = input("촬영할 어휘를 입력하세요: ").strip()
        if word not in sign_words:
            print("❌ 존재하지 않는 어휘입니다!")
            cap.release()
            return
        words_to_record = [word]
    else:
        print("❌ 잘못된 선택입니다!")
        cap.release()
        return
    
    # 각 어휘별 촬영
    for word_idx, word in enumerate(words_to_record):
        print(f"\n[{word_idx+1}/{len(words_to_record)}] '{word}' 촬영")
        print("=" * 40)
        
        word_dir = os.path.join('dataset', word)
        
        # 이미 촬영된 프레임 개수 확인
        existing_frames = len([f for f in os.listdir(word_dir) if f.endswith('.pkl')])
        
        print(f"📁 저장 위치: {word_dir}")
        print(f"📊 기존 프레임: {existing_frames}개")
        print(f"🎯 목표: 100개 프레임")
        
        print("\n📹 촬영 방법:")
        print("   1. 위치 잡기")
        print("   2. 'c' 키를 누르면 촬영 시작")
        print("   3. 손이 인식되는 프레임은 자동 저장")
        print("   4. 'q' 키를 누르면 다음 어휘로 이동")
        
        input("\nEnter를 눌러 시작하세요...")
        
        frame_count = 0
        recording = False
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 프레임 크기 조정 (빠른 처리)
            frame = cv2.resize(frame, (1280, 720))
            frame_height, frame_width = frame.shape[:2]
            
            # 손 인식
            landmarks = extract_landmarks_from_frame(frame)
            
            # 배경 패널
            panel_height = 80
            cv2.rectangle(frame, (0, 0), (frame_width, panel_height),
                         (30, 30, 30), -1)
            
            if recording:
                status = "🔴 REC (촬영 중)"
                status_color = (0, 0, 255)
            else:
                status = "⚫ READY"
                status_color = (100, 100, 100)
            
            cv2.putText(frame, f"'{word}' {status}", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
            
            cv2.putText(frame, f"Frames: {frame_count}/100 | Press 'c' to record, 'q' to next",
                       (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            # 손 그리기
            if landmarks:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(frame_rgb)
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(frame, hand_landmarks,
                                                 mp_hands.HAND_CONNECTIONS)
                
                # 촬영 중일 때 프레임 저장
                if recording and landmarks:
                    pkl_path = os.path.join(word_dir, f"frame_{existing_frames + frame_count:03d}.pkl")
                    with open(pkl_path, 'wb') as f:
                        pickle.dump(landmarks, f)
                    
                    frame_count += 1
                    
                    # 100개 도달하면 자동 이동
                    if frame_count >= 100:
                        print(f"\n✅ '{word}' 촬영 완료! (100개 프레임)")
                        recording = False
                        break
            
            cv2.imshow(f"Recording: {word}", frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('c'):
                recording = not recording
                if recording:
                    print(f"🔴 촬영 시작 (목표: 100 프레임)")
                else:
                    print(f"⏹️ 촬영 중지 ({frame_count}개 프레임)")
            elif key == ord('q'):
                recording = False
                break
        
        if frame_count > 0:
            print(f"✅ '{word}': {frame_count}개 프레임 저장됨")
        else:
            print(f"⚠️ '{word}': 저장된 프레임 없음")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n✅ 촬영 완료!")


def extract_from_video_file(sign_words):
    """영상 파일에서 프레임 추출"""
    
    print("\n" + "=" * 60)
    print("영상 파일에서 손 좌표 추출")
    print("=" * 60)
    
    print(f"\n사용 가능한 어휘: {', '.join(sign_words)}")
    word = input("\n대상 어휘를 입력하세요: ").strip()
    
    if word not in sign_words:
        print("❌ 존재하지 않는 어휘입니다!")
        return
    
    video_path = input("영상 파일 경로를 입력하세요 (예: video.mp4): ").strip()
    
    if not os.path.exists(video_path):
        print(f"❌ 파일을 찾을 수 없습니다: {video_path}")
        return
    
    print(f"\n🎬 파일 열기: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("❌ 영상 파일을 열 수 없습니다!")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"✅ 영상 정보:")
    print(f"   FPS: {fps:.1f}")
    print(f"    총 프레임: {total_frames}")
    print(f"    길이: {duration:.1f}초")
    
    word_dir = os.path.join('dataset', word)
    existing_frames = len([f for f in os.listdir(word_dir) if f.endswith('.pkl')])
    
    frame_count = 0
    processed_frames = 0
    
    print(f"\n🔄 프레임 추출 중...\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        processed_frames += 1
        
        # 프레임 크기 조정
        frame = cv2.resize(frame, (1280, 720))
        
        # 손 좌표 추출
        landmarks = extract_landmarks_from_frame(frame)
        
        if landmarks:
            pkl_path = os.path.join(word_dir, 
                                   f"frame_{existing_frames + frame_count:03d}.pkl")
            with open(pkl_path, 'wb') as f:
                pickle.dump(landmarks, f)
            
            frame_count += 1
        
        # 진행도 표시
        if processed_frames % 30 == 0:
            progress = (processed_frames / total_frames) * 100
            print(f"   진행도: {progress:.1f}% | 추출된 프레임: {frame_count}개")
    
    cap.release()
    
    print(f"\n✅ 추출 완료!")
    print(f"   처리된 프레임: {processed_frames}개")
    print(f"   손 인식된 프레임: {frame_count}개")
    print(f"   저장 위치: {word_dir}")


def show_statistics():
    """데이터셋 통계 보여주기"""
    
    print("\n" + "=" * 60)
    print("📊 데이터셋 통계")
    print("=" * 60)
    
    dataset_dir = 'dataset'
    
    if not os.path.exists(dataset_dir):
        print("❌ 데이터셋 폴더가 없습니다!")
        return
    
    sign_words = os.listdir(dataset_dir)
    
    total_frames = 0
    stats = {}
    
    for word in sorted(sign_words):
        word_dir = os.path.join(dataset_dir, word)
        frame_count = len([f for f in os.listdir(word_dir) if f.endswith('.pkl')])
        stats[word] = frame_count
        total_frames += frame_count
    
    print(f"\n총 어휘: {len(stats)}개")
    print(f"총 프레임: {total_frames}개\n")
    
    print("📋 어휘별 프레임 수:")
    for word, count in sorted(stats.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * (count // 10)
        print(f"   {word:10s} | {bar:20s} | {count:4d}")
    
    # 평균
    avg_frames = total_frames / len(stats) if stats else 0
    print(f"\n📈 평균: {avg_frames:.1f}개 프레임/어휘")
    
    # 권장사항
    if total_frames < 5000:
        print(f"\n⚠️ 권장: 최소 5,000개 프레임이 필요합니다. (현재: {total_frames}개)")
    else:
        print(f"\n✅ 충분한 데이터량입니다!")


# ============================================================================
# 메인 메뉴
# ============================================================================

def main():
    """메인 메뉴"""
    
    # 데이터셋 폴더 생성
    sign_words = create_dataset_structure()
    
    while True:
        print("\n" + "=" * 60)
        print("📋 데이터 수집 메뉴")
        print("=" * 60)
        print("\n1. 웹캠으로 실시간 촬영")
        print("2. 영상 파일에서 추출")
        print("3. 데이터셋 통계 보기")
        print("4. 종료")
        
        choice = input("\n선택 (1-4): ").strip()
        
        if choice == '1':
            record_from_webcam(sign_words)
        elif choice == '2':
            extract_from_video_file(sign_words)
        elif choice == '3':
            show_statistics()
        elif choice == '4':
            print("\n👋 프로그램을 종료합니다.")
            break
        else:
            print("❌ 잘못된 선택입니다!")


if __name__ == '__main__':
    main()

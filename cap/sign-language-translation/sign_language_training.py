"""
한국 수어 인식 모델 학습 스크립트
=================================
이 스크립트는 수어 영상에서 추출한 손 좌표 데이터로
딥러닝 모델을 학습하고 평가합니다.

실행 방법:
    python sign_language_training.py
"""

import os
import pickle
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# TensorFlow/Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

# 데이터 처리
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# 한글 폰트 설정 (그래프에서 한글 표시)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("한국 수어 인식 모델 학습")
print("=" * 60)

# ============================================================================
# 1단계: 데이터 로드 및 전처리
# ============================================================================

print("\n[1단계] 데이터 로드 중...")

def load_data_from_pickle(dataset_dir='dataset'):
    """
    dataset 폴더에서 pickle 파일들을 로드하는 함수
    
    폴더 구조:
    dataset/
    ├── 안녕/
    │   ├── frame_001.pkl
    │   ├── frame_002.pkl
    │   └── ...
    ├── 감사/
    │   ├── frame_001.pkl
    │   └── ...
    └── ...
    """
    X = []  # 손 좌표 데이터
    y = []  # 라벨 (어휘 인덱스)
    
    # 사전이 없으면 생성
    if not os.path.exists(dataset_dir):
        print(f"❌ '{dataset_dir}' 폴더가 없습니다!")
        print("먼저 데이터를 수집해야 합니다.")
        return None, None, None
    
    # 모든 수어 어휘 폴더 가져오기
    sign_words = sorted([d for d in os.listdir(dataset_dir) 
                        if os.path.isdir(os.path.join(dataset_dir, d))])
    
    if not sign_words:
        print(f"❌ '{dataset_dir}' 폴더에 데이터가 없습니다!")
        return None, None, None
    
    # 어휘 → 인덱스 맵핑
    word_to_idx = {word: idx for idx, word in enumerate(sign_words)}
    
    print(f"✅ 발견된 어휘: {len(sign_words)}개")
    print(f"   어휘 목록: {', '.join(sign_words[:10])}{'...' if len(sign_words) > 10 else ''}")
    
    # 각 어휘별로 pickle 파일 로드
    for word_idx, word in enumerate(sign_words):
        word_dir = os.path.join(dataset_dir, word)
        pkl_files = sorted([f for f in os.listdir(word_dir) if f.endswith('.pkl')])
        
        print(f"  ({word_idx+1}/{len(sign_words)}) '{word}': {len(pkl_files)}개 프레임 로드 중...", end='')
        
        for pkl_file in pkl_files:
            pkl_path = os.path.join(word_dir, pkl_file)
            
            try:
                with open(pkl_path, 'rb') as f:
                    landmarks = pickle.load(f)
                    
                    # 손 좌표를 1D 배열로 변환 (63차원)
                    landmarks_array = np.array(landmarks).flatten()
                    
                    # 길이가 63이 아니면 패딩/자르기
                    if len(landmarks_array) < 63:
                        landmarks_array = np.pad(landmarks_array, 
                                               (0, 63 - len(landmarks_array)))
                    else:
                        landmarks_array = landmarks_array[:63]
                    
                    X.append(landmarks_array)
                    y.append(word_idx)
            
            except Exception as e:
                print(f"⚠️ 오류: {pkl_file} - {str(e)}")
                continue
        
        print(f" ✅")
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\n✅ 데이터 로드 완료!")
    print(f"   전체 데이터: X={X.shape}, y={y.shape}")
    print(f"   특징 차원: {X.shape[1]}")
    print(f"   클래스 수: {len(sign_words)}")
    
    return X, y, word_to_idx


# 데이터 로드
X, y, word_to_idx = load_data_from_pickle('dataset')

if X is None:
    print("\n❌ 데이터를 찾을 수 없습니다.")
    print("먼저 다음을 실행해주세요:")
    print("  1. 수어 영상 촬영")
    print("  2. 프레임 추출 및 손 좌표 저장")
    exit(1)

# 역맵핑 (인덱스 → 어휘)
idx_to_word = {v: k for k, v in word_to_idx.items()}

# 데이터 정보 출력
print(f"\n📊 데이이터 분포:")
unique, counts = np.unique(y, return_counts=True)
for idx, count in zip(unique, counts):
    print(f"   '{idx_to_word[idx]}': {count}개")

# ============================================================================
# 2단계: 데이터 정규화 및 분할
# ============================================================================

print("\n[2단계] 데이터 전처리 중...")

# 정규화 (중요!)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"✅ 데이터 정규화 완료")
print(f"   Mean: {X_scaled.mean():.6f}, Std: {X_scaled.std():.6f}")

# 학습/테스트 분할 (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\n✅ 데이터 분할 완료")
print(f"   학습 데이터: {X_train.shape[0]}개")
print(f"   테스트 데이터: {X_test.shape[0]}개")

# 추가 검증 데이터로 분할 (학습/검증 = 80/20)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print(f"   최종 학습 데이터: {X_train.shape[0]}개")
print(f"   검증 데이터: {X_val.shape[0]}개")

# ============================================================================
# 3단계: 모델 구축
# ============================================================================

print("\n[3단계] 모델 구축 중...")

num_classes = len(word_to_idx)
input_dim = X_train.shape[1]

# 모델 정의
model = keras.Sequential([
    # 첫 번째 은닉층
    layers.Dense(256, activation='relu', input_shape=(input_dim,)),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    # 두 번째 은닉층
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    # 세 번째 은닉층
    layers.Dense(64, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    
    # 네 번째 은닉층
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.1),
    
    # 출력층 (소프트맥스)
    layers.Dense(num_classes, activation='softmax')
])

# 모델 컴파일
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("✅ 모델 구축 완료")
print("\n모델 구조:")
model.summary()

# ============================================================================
# 4단계: 모델 학습
# ============================================================================

print("\n[4단계] 모델 학습 중...")
print("(이 과정은 몇 분 걸릴 수 있습니다)\n")

# 콜백 정의
early_stopping = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=0.00001,
    verbose=1
)

# 모델 학습
history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

print("\n✅ 모델 학습 완료!")

# ============================================================================
# 5단계: 모델 평가
# ============================================================================

print("\n[5단계] 모델 평가 중...")

# 테스트 데이터로 예측
y_pred_proba = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_proba, axis=1)

# 성능 지표 계산
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"\n🎯 전체 성능 지표:")
print(f"   정확도 (Accuracy): {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"   정밀도 (Precision): {precision:.4f}")
print(f"   재현율 (Recall): {recall:.4f}")
print(f"   F1-Score: {f1:.4f}")

# 클래스별 성능
print(f"\n📊 클래스별 성능:")
print(classification_report(y_test, y_pred, 
                          target_names=list(idx_to_word.values()),
                          digits=4,
                          zero_division=0))

# ============================================================================
# 6단계: 시각화
# ============================================================================

print("\n[6단계] 결과 시각화 중...")

# 학습 곡선
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 손실 곡선
axes[0].plot(history.history['loss'], label='Training Loss')
axes[0].plot(history.history['val_loss'], label='Validation Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Model Loss Over Epochs')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 정확도 곡선
axes[1].plot(history.history['accuracy'], label='Training Accuracy')
axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Model Accuracy Over Epochs')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
print("✅ 그래프 저장: training_history.png")

# 혼동 행렬 (Confusion Matrix)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
           xticklabels=list(idx_to_word.values()),
           yticklabels=list(idx_to_word.values()))
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=100, bbox_inches='tight')
print("✅ 혼동 행렬 저장: confusion_matrix.png")

# ============================================================================
# 7단계: 모델 및 메타데이터 저장
# ============================================================================

print("\n[7단계] 모델 저장 중...")

# 모델 저장
model.save('sign_language_model.h5')
print("✅ 모델 저장: sign_language_model.h5")

# 정규화 파라미터 저장
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✅ 정규화 파라미터 저장: scaler.pkl")

# 어휘 맵 저장
with open('word_to_idx.json', 'w', encoding='utf-8') as f:
    json.dump(word_to_idx, f, ensure_ascii=False, indent=2)
print("✅ 어휘 맵 저장: word_to_idx.json")

# 성능 보고서 저장
report = {
    'model_name': 'Sign Language Recognition Model',
    'accuracy': float(accuracy),
    'precision': float(precision),
    'recall': float(recall),
    'f1_score': float(f1),
    'num_classes': num_classes,
    'num_features': input_dim,
    'num_training_samples': len(X_train),
    'num_test_samples': len(X_test),
    'sign_words': list(idx_to_word.values()),
    'class_distribution': {
        idx_to_word[i]: int(counts[i]) for i, counts in 
        enumerate(np.unique(y, return_counts=True)[1])
    }
}

with open('model_report.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("✅ 성능 보고서 저장: model_report.json")

# ============================================================================
# 8단계: 테스트
# ============================================================================

print("\n[8단계] 모델 테스트...")

# 테스트 샘플로 예측
test_idx = np.random.randint(0, len(X_test))
test_sample = X_test[test_idx:test_idx+1]
test_true_label = idx_to_word[y_test[test_idx]]

prediction = model.predict(test_sample, verbose=0)
predicted_idx = np.argmax(prediction)
predicted_label = idx_to_word[predicted_idx]
confidence = prediction[0][predicted_idx]

print(f"\n📝 테스트 예측:")
print(f"   실제 라벨: {test_true_label}")
print(f"   예측 라벨: {predicted_label}")
print(f"   신뢰도: {confidence:.4f} ({confidence*100:.2f}%)")

# 상위 3개 예측
top3_indices = np.argsort(prediction[0])[-3:][::-1]
print(f"\n   상위 3개 예측:")
for rank, idx in enumerate(top3_indices, 1):
    print(f"      {rank}. {idx_to_word[idx]}: {prediction[0][idx]:.4f}")

# ============================================================================
# 최종 요약
# ============================================================================

print("\n" + "=" * 60)
print("✅ 모든 작업 완료!")
print("=" * 60)

print("\n📁 생성된 파일들:")
print("   1. sign_language_model.h5 - 학습된 모델")
print("   2. scaler.pkl - 정규화 파라미터")
print("   3. word_to_idx.json - 어휘 맵")
print("   4. model_report.json - 성능 보고서")
print("   5. training_history.png - 학습 곡선")
print("   6. confusion_matrix.png - 혼동 행렬")

print("\n📊 모델 성능:")
print(f"   정확도: {accuracy*100:.2f}%")
print(f"   F1-Score: {f1:.4f}")

if accuracy >= 0.90:
    print(f"\n🎉 성공! 모델이 충분히 좋습니다. (정확도 >= 90%)")
elif accuracy >= 0.80:
    print(f"\n👍 괜찮습니다. 더 많은 데이터나 튜닝으로 개선 가능합니다.")
else:
    print(f"\n⚠️ 정확도를 높이기 위해 더 많은 데이터가 필요합니다.")

print("\n💡 다음 단계:")
print("   1. real_time_inference.py로 실시간 인식 테스트")
print("   2. flask_api.py로 API 서버 시작")
print("   3. UI팀과 통합")

print("=" * 60)

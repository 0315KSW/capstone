"""
수어 인식 Flask API 서버
=======================
학습된 모델을 HTTP API로 제공합니다.
UI팀이 이 API를 호출해서 수어를 인식할 수 있습니다.

실행 방법:
    python flask_api_server.py

API 엔드포인트:
    POST http://localhost:5000/api/predict
    Body: {"landmarks": [[[x1, y1, z1], [x2, y2, z2], ...]]}

테스트:
    curl -X POST http://localhost:5000/api/predict \
         -H "Content-Type: application/json" \
         -d '{"landmarks": [[...]]}'
"""

import json
import pickle
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
import logging

print("=" * 60)
print("Flask API 서버 초기화 중...")
print("=" * 60)

# ============================================================================
# Flask 앱 설정
# ============================================================================

app = Flask(__name__)
CORS(app)  # 크로스 도메인 요청 허용 (웹에서 접근 가능)

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# 모델 및 전처리 도구 로드
# ============================================================================

print("\n[로드] 모델과 관련 파일들을 불러오고 있습니다...")

try:
    # 모델 로드
    model = tf.keras.models.load_model('sign_language_model.h5')
    logger.info("✅ 모델 로드 완료")
    
    # 정규화 도구 로드
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    logger.info("✅ 정규화 도구 로드 완료")
    
    # 어휘 맵 로드
    with open('word_to_idx.json', 'r', encoding='utf-8') as f:
        word_to_idx = json.load(f)
    idx_to_word = {int(v): k for k, v in word_to_idx.items()}
    logger.info(f"✅ 어휘 맵 로드 완료: {len(word_to_idx)}개 어휘")
    
except FileNotFoundError as e:
    logger.error(f"❌ 오류: {e}")
    logger.error("먼저 sign_language_training.py를 실행해주세요!")
    exit(1)

# ============================================================================
# API 엔드포인트 정의
# ============================================================================

@app.route('/', methods=['GET'])
def index():
    """
    홈페이지 - API 정보 제공
    """
    return jsonify({
        'name': 'Sign Language Recognition API',
        'version': '1.0.0',
        'endpoints': {
            'POST /api/predict': '손 좌표로 수어 인식',
            'GET /api/words': '사용 가능한 모든 수어 단어 조회',
            'GET /api/health': '서버 상태 확인'
        },
        'example_request': {
            'landmarks': 'array of shape (num_hands, 21, 3) - 손가락 좌표'
        }
    })


@app.route('/api/health', methods=['GET'])
def health():
    """
    서버 상태 확인
    """
    return jsonify({
        'status': 'ok',
        'model': 'Sign Language Recognition',
        'num_classes': len(word_to_idx)
    })


@app.route('/api/words', methods=['GET'])
def get_words():
    """
    사용 가능한 모든 수어 단어 반환
    """
    return jsonify({
        'num_words': len(word_to_idx),
        'words': list(word_to_idx.keys())
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    손 좌표 데이터로 수어 인식
    
    요청 형식:
    {
        "landmarks": [
            [x1, y1, z1],  # 손가락 1
            [x2, y2, z2],  # 손가락 2
            ...
            [x21, y21, z21]  # 손가락 21
        ]
    }
    
    응답 형식:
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
    """
    
    try:
        # 요청 데이터 파싱
        data = request.get_json()
        
        if not data or 'landmarks' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing "landmarks" field in request'
            }), 400
        
        landmarks = data['landmarks']
        
        # 데이터 검증
        landmarks_array = np.array(landmarks).flatten()
        
        if len(landmarks_array) == 0:
            return jsonify({
                'success': False,
                'error': 'Empty landmarks array'
            }), 400
        
        # 길이 조정 (63차원으로)
        if len(landmarks_array) < 63:
            landmarks_array = np.pad(landmarks_array, 
                                    (0, 63 - len(landmarks_array)))
        else:
            landmarks_array = landmarks_array[:63]
        
        # 정규화
        try:
            landmarks_scaled = scaler.transform([landmarks_array])
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Normalization error: {str(e)}'
            }), 400
        
        # 모델로 예측
        prediction = model.predict(landmarks_scaled, verbose=0)
        
        # 상위 예측
        predicted_idx = np.argmax(prediction)
        confidence = float(prediction[0][predicted_idx])
        predicted_word = idx_to_word[predicted_idx]
        
        # 상위 3개 예측
        top_3_indices = np.argsort(prediction[0])[-3:][::-1]
        top_3_predictions = []
        for idx in top_3_indices:
            top_3_predictions.append({
                'word': idx_to_word[idx],
                'confidence': float(prediction[0][idx])
            })
        
        # 응답
        return jsonify({
            'success': True,
            'predicted_word': predicted_word,
            'confidence': confidence,
            'top_3_predictions': top_3_predictions,
            'all_predictions': {
                idx_to_word[i]: float(prediction[0][i])
                for i in range(len(idx_to_word))
            }
        })
    
    except Exception as e:
        logger.error(f"❌ 예측 중 오류: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    """
    여러 개의 손 좌표를 한 번에 처리
    (성능 개선 목적)
    
    요청 형식:
    {
        "batch": [
            {"landmarks": [...]},
            {"landmarks": [...]},
            ...
        ]
    }
    """
    
    try:
        data = request.get_json()
        
        if not data or 'batch' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing "batch" field'
            }), 400
        
        batch = data['batch']
        results = []
        
        for item in batch:
            if 'landmarks' not in item:
                results.append({'error': 'Missing landmarks'})
                continue
            
            landmarks = item['landmarks']
            landmarks_array = np.array(landmarks).flatten()
            
            # 길이 조정
            if len(landmarks_array) < 63:
                landmarks_array = np.pad(landmarks_array,
                                        (0, 63 - len(landmarks_array)))
            else:
                landmarks_array = landmarks_array[:63]
            
            # 정규화
            landmarks_scaled = scaler.transform([landmarks_array])
            
            # 예측
            prediction = model.predict(landmarks_scaled, verbose=0)
            predicted_idx = np.argmax(prediction)
            confidence = float(prediction[0][predicted_idx])
            
            results.append({
                'word': idx_to_word[predicted_idx],
                'confidence': confidence
            })
        
        return jsonify({
            'success': True,
            'results': results
        })
    
    except Exception as e:
        logger.error(f"❌ 배치 예측 중 오류: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/model_info', methods=['GET'])
def model_info():
    """
    모델 정보 조회
    """
    try:
        with open('model_report.json', 'r', encoding='utf-8') as f:
            report = json.load(f)
        
        return jsonify({
            'success': True,
            'model_info': report
        })
    except:
        return jsonify({
            'success': True,
            'model_info': {
                'num_classes': len(word_to_idx),
                'input_dim': 63,
                'num_words': len(word_to_idx),
                'words': list(word_to_idx.keys())
            }
        })


# ============================================================================
# 에러 핸들러
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """404 에러"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found',
        'available_endpoints': [
            'GET /',
            'GET /api/health',
            'GET /api/words',
            'POST /api/predict',
            'POST /api/batch_predict',
            'GET /api/model_info'
        ]
    }), 404


@app.errorhandler(500)
def server_error(error):
    """500 에러"""
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


# ============================================================================
# 서버 실행
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 Flask API 서버 시작")
    print("=" * 60)
    print("\n📡 서버 주소: http://localhost:5000")
    print("\n📋 사용 가능한 엔드포인트:")
    print("   - GET  /                   (홈페이지)")
    print("   - GET  /api/health         (서버 상태)")
    print("   - GET  /api/words          (사용 가능한 단어)")
    print("   - POST /api/predict        (수어 인식)")
    print("   - POST /api/batch_predict  (배치 처리)")
    print("   - GET  /api/model_info     (모델 정보)")
    
    print("\n💡 테스트 방법:")
    print("   curl http://localhost:5000/api/health")
    print("   curl http://localhost:5000/api/words")
    
    print("\n⚠️  종료하려면 Ctrl+C를 누르세요")
    print("=" * 60 + "\n")
    
    # 서버 실행
    app.run(
        host='0.0.0.0',      # 모든 인터페이스에서 접수
        port=5000,            # 포트
        debug=False,          # 프로덕션 환경
        threaded=True         # 멀티스레딩 지원
    )

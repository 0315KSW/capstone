#상위 폴더 전체를 봄
#NIA_SL_WORD... 폴더들을 자동 탐색
#각 폴더마다 똑같이 변환
#.npy를 여러 개 자동 저장
#폴더 여러 개 / 파일 여러 개 자동 처리
#그 폴더 안 JSON 30개 읽음

import os
import json
import numpy as np


# 1. keypoint 폴더들이 들어있는 상위 폴더
base_folder = r'C:\university\capstone\new'

# 2. npy 저장 폴더
output_folder = os.path.join(base_folder, 'npy_output')
os.makedirs(output_folder, exist_ok=True)

# 3. 처리할 프레임 수
sequence_length = 30

# 4. 해상도 기준
IMG_WIDTH = 1920.0
IMG_HEIGHT = 1080.0

# 5. 처리할 폴더 목록 찾기
# 예: NIA_SL_WORD1520_REAL01_F, NIA_SL_WORD1519_REAL01_R ...
target_folders = [
    folder_name
    for folder_name in os.listdir(base_folder)
    if os.path.isdir(os.path.join(base_folder, folder_name))
    and folder_name.startswith('NIA_SL_WORD')
]

print(f'발견된 폴더 수: {len(target_folders)}')


def convert_folder_to_sequence(folder_path: str, sequence_len: int = 30) -> np.ndarray | None:
    """한 폴더 안의 JSON 파일들을 읽어 (sequence_len, 42) 배열 생성"""
    json_files = sorted(
        [f for f in os.listdir(folder_path) if f.endswith('.json')]
    )

    if len(json_files) < sequence_len:
        print(f'[건너뜀] 파일 수 부족: {folder_path} ({len(json_files)}개)')
        return None

    sequence_data = []

    for file_name in json_files[:sequence_len]:
        file_path = os.path.join(folder_path, file_name)

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            raw_hand = data['people']['hand_right_keypoints_2d']

            refined_points = []
            for i in range(0, len(raw_hand), 3):
                norm_x = raw_hand[i] / IMG_WIDTH
                norm_y = raw_hand[i + 1] / IMG_HEIGHT
                refined_points.append(norm_x)
                refined_points.append(norm_y)

            frame_array = np.array(refined_points, dtype=np.float32)

            # 21개 keypoint * (x,y) = 42개가 맞는지 확인
            if frame_array.shape != (42,):
                print(f'[건너뜀] 좌표 개수 이상: {file_path} -> {frame_array.shape}')
                return None

            sequence_data.append(frame_array)

        except Exception as e:
            print(f'[오류] {file_path}')
            print(e)
            return None

    sequence_np = np.array(sequence_data, dtype=np.float32)

    if sequence_np.shape != (sequence_len, 42):
        print(f'[건너뜀] 최종 shape 이상: {folder_path} -> {sequence_np.shape}')
        return None

    return sequence_np


success_count = 0

for folder_name in target_folders:
    folder_path = os.path.join(base_folder, folder_name)

    sequence_np = convert_folder_to_sequence(folder_path, sequence_length)
    if sequence_np is None:
        continue

    # 예: NIA_SL_WORD1520_REAL01_F.npy
    save_name = f'{folder_name}.npy'
    save_path = os.path.join(output_folder, save_name)

    np.save(save_path, sequence_np)
    print(f'[저장 완료] {save_name} / shape={sequence_np.shape}')
    success_count += 1

print('-' * 50)
print(f'총 저장 완료: {success_count}개')
print(f'저장 폴더: {output_folder}')
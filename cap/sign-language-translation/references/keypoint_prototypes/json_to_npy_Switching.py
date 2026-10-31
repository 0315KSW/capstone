#전체 폴더 전부 변환
#또는 F만/ R만 / L만 / U만 / D만
#필요할 때 MODE 값만 바꿔서 스위칭

import os
import json
import numpy as np

# ====== 설정 ======
base_folder = r'C:\university\capstone\new'
output_folder = os.path.join(base_folder, 'npy_output')
os.makedirs(output_folder, exist_ok=True)

sequence_length = 30
IMG_WIDTH = 1920.0
IMG_HEIGHT = 1080.0

# 사용할 모드:
# 'ALL' = 전체
# 'F'   = 정면
# 'R'   = 오른쪽
# 'L'   = 왼쪽
# 'U'   = 위
# 'D'   = 아래
MODE = 'ALL'
# =================


def get_target_folders(base_folder: str, mode: str) -> list[str]:
    folders = []

    for folder_name in os.listdir(base_folder):
        folder_path = os.path.join(base_folder, folder_name)

        if not os.path.isdir(folder_path):
            continue

        if not folder_name.startswith('NIA_SL_WORD'):
            continue

        if mode != 'ALL':
            if not folder_name.endswith(f'_{mode}'):
                continue

        folders.append(folder_name)

    return sorted(folders)


def convert_folder_to_sequence(folder_path: str, sequence_len: int) -> np.ndarray | None:
    json_files = sorted([
        f for f in os.listdir(folder_path)
        if f.endswith('.json')
    ])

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

            if frame_array.shape != (42,):
                print(f'[건너뜀] 좌표 개수 이상: {file_path} -> {frame_array.shape}')
                return None

            sequence_data.append(frame_array)

        except Exception as e:
            print(f'[오류] {file_path}')
            print(f'오류 내용: {e}')
            return None

    sequence_np = np.array(sequence_data, dtype=np.float32)

    if sequence_np.shape != (sequence_len, 42):
        print(f'[건너뜀] 최종 shape 이상: {folder_path} -> {sequence_np.shape}')
        return None

    return sequence_np


def main():
    target_folders = get_target_folders(base_folder, MODE)

    print(f'현재 모드: {MODE}')
    print(f'처리 폴더 수: {len(target_folders)}')

    success_count = 0
    fail_count = 0

    for folder_name in target_folders:
        folder_path = os.path.join(base_folder, folder_name)

        sequence_np = convert_folder_to_sequence(folder_path, sequence_length)
        if sequence_np is None:
            fail_count += 1
            continue

        save_name = f'{folder_name}.npy'
        save_path = os.path.join(output_folder, save_name)

        np.save(save_path, sequence_np)
        print(f'[저장 완료] {save_name} / shape={sequence_np.shape}')
        success_count += 1

    print('-' * 50)
    print(f'총 성공: {success_count}개')
    print(f'총 실패: {fail_count}개')
    print(f'저장 폴더: {output_folder}')


if __name__ == '__main__':
    main()
#폴더 하나만 지정
#그 폴더 안 JSON 30개 읽음
#(30, 42) 만들고
#.npy 1개 저장
#단어 1개 / 각도 1개 / 파일 1개

import os
import json
import numpy as np

# JSON 폴더 경로
folder_path = r'C:\university\capstone\new\NIA_SL_WORD1520_REAL01_R'

# 폴더 안 JSON 파일 목록 정렬
json_files = sorted([
    f for f in os.listdir(folder_path)
    if f.endswith('.json')
])

sequence_data = []

# 앞 30개 프레임만 사용
for file_name in json_files[:30]:
    file_path = os.path.join(folder_path, file_name)

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    raw_hand = data['people']['hand_right_keypoints_2d']

    refined_points = []
    for i in range(0, len(raw_hand), 3):
        norm_x = raw_hand[i] / 1920.0
        norm_y = raw_hand[i + 1] / 1080.0
        refined_points.append(norm_x)
        refined_points.append(norm_y)

    frame_array = np.array(refined_points)
    sequence_data.append(frame_array)

sequence_np = np.array(sequence_data)

print("시퀀스 형태:", sequence_np.shape)   # 기대값: (30, 42)

np.save('word_pain_01.npy', sequence_np)
print("저장 완료: word_pain_01.npy")
save_path = r'C:\university\capstone\new\word_pain_01.npy'
np.save(save_path, sequence_np)
print("저장 완료:", save_path)
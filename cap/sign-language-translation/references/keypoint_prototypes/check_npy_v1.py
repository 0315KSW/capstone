#폴더 전체 → 자동 확인

import os
import numpy as np

# npy 파일 있는 폴더
folder_path = r'C:\university\capstone\new\npy_output'

# npy 파일 목록 가져오기
npy_files = [f for f in os.listdir(folder_path) if f.endswith('.npy')]

print(f"총 파일 수: {len(npy_files)}")

for file_name in npy_files:
    file_path = os.path.join(folder_path, file_name)

    data = np.load(file_path)

    print("=" * 40)
    print("파일:", file_name)
    print("shape:", data.shape)

    # 앞 1개 프레임만 출력
    print("첫 프레임:", data[0][:6])  # 너무 길어서 일부만
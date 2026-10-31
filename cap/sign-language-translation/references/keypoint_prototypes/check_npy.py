import numpy as np

data = np.load('word_pain_01.npy') #파일 변경 되면 수정 필요

print("프레임 수:", len(data))

for i in range(3):
    print(f"{i}번째 프레임:", data[i])
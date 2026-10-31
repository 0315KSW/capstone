# 원본 키포인트 전처리 스크립트

로컬에서 사용하던 스크립트 5개의 내용을 그대로 보관합니다.
파일별 SHA256은 `SOURCE_MANIFEST.json`에 기록했습니다.

| 파일 | 원래 용도 |
|---|---|
| `json_to_npy.py` | 시퀀스 폴더 하나를 변환 |
| `json_to_npy_all.py` | 여러 `NIA_SL_WORD*` 폴더를 변환 |
| `json_to_npy_Switching.py` | 촬영 방향을 선택해 변환 |
| `check_npy.py` | NPY 하나의 앞 프레임 확인 |
| `check_npy_v1.py` | 폴더 안의 NPY 파일 검사 |

원본에는 당시의 고정 경로와 최상위 실행 코드가 있습니다. 원본 그대로 실행할 때는 입력·출력 경로를 먼저 설정해야 합니다.
새 경로에서의 변환과 검사는 저장소의 `tools/keypoints.py` 명령을 사용합니다.
일부 원본은 `float64`, 통합 도구는 `float32`로 출력하므로 파일 자체의 바이트 일치를 목표로 하지 않습니다.

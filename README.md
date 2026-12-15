# cv-panorama-project

# NumPy Panorama Stitching Pipeline

순수 `NumPy`와 `numpy.linalg`로 구현한 파노라마 스티칭 파이프라인 및 단계별 비교 실험(`E1a`–`E9`) 코드입니다. (`cv2`는 이미지 I/O, 흑백 변환, 시각화에만 사용)

## Original Videos
용량 문제로 `.gitignore`에 제외된 원본 영상(`set1`, `set2`)은 아래 링크에서 확인할 수 있습니다.
Google Drive:** https://drive.google.com/drive/folders/1AXZYcNB4Dr2RqJ2V19TU0jq9KiT9k4vk?usp=sharing

## Quick Start
```bash
pip install -r requirements.txt
python run_experiments.py

## Files
features.py / geometry.py: Harris·SIFT 검출 및 매칭, 정규화 DLT·RANSAC 호모그래피 추정, 워핑 및 선형 블렌딩 구현

extract_frames.py / pick_checkpoints.py: 프레임 추출 및 수동 대응점(checkpoints.json) 생성

run_experiments.py / test_pairs.py: 전체 실험(E1a–E9) 실행 및 results/ 그래프·통계 출력

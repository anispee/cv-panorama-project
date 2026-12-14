import cv2
import glob
import json
import os
import numpy as np

# 파이참 프로젝트 폴더 바로 아래에 set1 폴더가 있을 때의 경로
FRAME_DIR = "data/set1"
OUTPUT_JSON = "set1/checkpoints.json"
POINTS_PER_PAIR = 5  # 명세서 요구사항: 쌍당 5개


def pick_points():
    frame_paths = sorted(glob.glob(os.path.join(FRAME_DIR, "frame_*.jpg")))
    if len(frame_paths) < 2:
        print(f"오류: '{FRAME_DIR}' 폴더에서 frame_*.jpg 파일을 2개 이상 찾지 못했습니다.")
        return

    checkpoints = {}

    for i in range(len(frame_paths) - 1):
        pair_key = f"{i}-{i + 1}"
        img1 = cv2.imread(frame_paths[i])
        img2 = cv2.imread(frame_paths[i + 1])

        h1, w1 = img1.shape[:2]

        # 모니터 화면에 2장이 나란히 잘 들어오도록 0.5배 축소 표시 (저장되는 좌표는 원본 1280px 기준으로 자동 변환됨)
        scale = 0.5
        vis1 = cv2.resize(img1, (0, 0), fx=scale, fy=scale)
        vis2 = cv2.resize(img2, (0, 0), fx=scale, fy=scale)
        offset_x = vis1.shape[1]

        canvas = np.hstack([vis1, vis2])
        pairs_list = []
        current_pt = []

        def mouse_callback(event, x, y, flags, param):
            nonlocal current_pt, canvas
            if event == cv2.EVENT_LBUTTONDOWN:
                # 1번째 클릭: 왼쪽 이미지 (frame i)
                if len(current_pt) == 0 and x < offset_x:
                    orig_x, orig_y = int(round(x / scale)), int(round(y / scale))
                    current_pt = [orig_x, orig_y]
                    cv2.circle(canvas, (x, y), 5, (0, 255, 0), -1)
                    cv2.imshow(window_name, canvas)

                # 2번째 클릭: 오른쪽 이미지 (frame i+1)
                elif len(current_pt) == 2 and x >= offset_x:
                    orig_x2 = int(round((x - offset_x) / scale))
                    orig_y2 = int(round(y / scale))
                    full_pair = current_pt + [orig_x2, orig_y2]
                    pairs_list.append(full_pair)

                    # 매칭 선 및 번호 그리기
                    pt1_vis = (int(current_pt[0] * scale), int(current_pt[1] * scale))
                    cv2.line(canvas, pt1_vis, (x, y), (0, 255, 255), 1)
                    cv2.circle(canvas, (x, y), 5, (0, 0, 255), -1)
                    cv2.putText(canvas, str(len(pairs_list)), (x + 8, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                    print(f"[{pair_key}] Point {len(pairs_list)}/{POINTS_PER_PAIR}: {full_pair}")
                    current_pt = []
                    cv2.imshow(window_name, canvas)

        window_name = f"Pair {pair_key} - Left then Right (5 pairs) | 'r': reset, 'q': quit"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)
        cv2.imshow(window_name, canvas)

        while len(pairs_list) < POINTS_PER_PAIR:
            key = cv2.waitKey(20) & 0xFF
            if key == ord('r'):  # 실수했을 때 현재 프레임 쌍 초기화
                pairs_list = []
                current_pt = []
                canvas = np.hstack([vis1, vis2])
                cv2.imshow(window_name, canvas)
                print(f"[{pair_key}] 초기화되었습니다. 처음부터 다시 찍으세요.")
            elif key == ord('q'):
                cv2.destroyAllWindows()
                return

        cv2.destroyWindow(window_name)
        checkpoints[pair_key] = pairs_list

    with open(OUTPUT_JSON, "w") as f:
        json.dump(checkpoints, f, indent=2)
    print(f"\n완료! '{OUTPUT_JSON}'에 총 {len(checkpoints)}개 쌍의 체크포인트가 저장되었습니다.")


if __name__ == "__main__":
    pick_points()
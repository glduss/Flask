# d50_image.py : 영상 말고 사진 한 장으로 가위바위보 판독
# 실행: python d50_image.py 사진경로   (경로를 안 주면 hand.jpg)
import sys
import cv2
from d50_analyzer import detect_hand, to_shape, count_fingers, save_event, CONNECTIONS

path = sys.argv[1] if len(sys.argv) > 1 else "img/img.jpg"
frame = cv2.imread(path)
if frame is None:                      # 경로가 틀리면 imread 는 None 을 돌려준다
    print(f"사진을 못 읽었어요: {path}")
    sys.exit()

result = detect_hand(frame)
shape = to_shape(result)
print(f"판독: {shape} (펴진 손가락 {count_fingers(result)}개)")
save_event(shape)                      # 기록 보기(/records)에도 남긴다

h, w = frame.shape[:2]
if result.hand_landmarks:
    points = [(int(p.x * w), int(p.y * h)) for p in result.hand_landmarks[0]]
    for a, b in CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 0, 0), 2)
    for point in points:
        cv2.circle(frame, point, 3, (0, 255, 0), -1)

cv2.imshow("D50 image", frame)
cv2.waitKey(0)                         # 사진은 아무 키나 누를 때까지 기다린다
cv2.destroyAllWindows()

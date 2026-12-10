# d50_analyzer.py : D46 가위바위보 판독을 Flask 뒤에서 돌린다
import csv
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

HERE = Path(__file__).parent
CSV_PATH = HERE / "events.csv"
MODEL_PATH = HERE / "hand_landmarker.task"
URL = "http://192.168.1.223/stream"   # 노트북 카메라면 0 으로 바꾸기

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

latest = {"result": "모름", "detail": "아직 판독 전"}   # 웹이 꺼내 볼 최신 결과


lock = threading.Lock()   # 카메라와 웹이 모델을 동시에 쓰지 않게 하는 자물쇠


def detect_hand(frame):
    """BGR 프레임에서 손 마디(랜드마크)를 찾는다.
    입력: OpenCV frame → 반환: MediaPipe 결과 (자물쇠로 동시 사용 막음)"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    with lock:
        return detector.detect(image)


def count_fingers(result):
    """펴진 손가락(검지~새끼, 엄지 제외) 개수를 센다.
    입력: 판독 결과 → 반환: 0~4 (손 없으면 0)"""
    if not result.hand_landmarks:
        return 0
    hand = result.hand_landmarks[0]
    count = 0
    for tip, joint in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if hand[tip].y < hand[joint].y:
            count += 1
    return count


def to_shape(result):
    """손가락 개수를 바위/가위/보로 바꾼다.
    입력: 판독 결과 → 반환: 0=바위, 2=가위, 4=보, 나머지/손없음=모름"""
    if not result.hand_landmarks:
        return "모름"
    count = count_fingers(result)
    return {0: "바위", 2: "가위", 4: "보"}.get(count, "모름")


def save_event(shape, camera="cam1"):
    """판독한 모양을 events.csv 맨 아래에 한 줄 추가한다.
    입력: shape, camera(기본 'cam1') → 저장: [시각, 카메라, 모양]"""
    with CSV_PATH.open("a", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([time.strftime("%H:%M:%S"), camera, shape])


def draw(frame, result):
    """손이 있으면 프레임 위에 마디 점과 뼈대 선을 그린다.
    입력: frame, 판독 결과 → 반환 없음 (frame을 직접 바꿈)"""
    h, w = frame.shape[:2]
    if result.hand_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in result.hand_landmarks[0]]
        for a, b in CONNECTIONS:
            cv2.line(frame, points[a], points[b], (255, 0, 0), 2)
        for point in points:
            cv2.circle(frame, point, 3, (0, 255, 0), -1)


def show(frame, result):
    """뼈대를 그린 프레임을 창에 띄운다.
    반환: ESC를 눌렀으면 True, 아니면 False"""
    draw(frame, result)
    cv2.imshow("D50", frame)
    return cv2.waitKey(1) == 27


def camera_loop():
    """카메라를 계속 읽어 latest를 갱신하고 모양이 바뀌면 CSV에 기록한다.
    ESC를 누르면 끝남, 연결이 끊기면 1초 뒤 다시 연결"""
    before = "모름"
    cap = cv2.VideoCapture(URL)
    while True:
        success, frame = cap.read()
        if not success:
            latest["detail"] = "카메라 연결 실패 (URL 확인)"
            time.sleep(1)
            cap.release()
            cap = cv2.VideoCapture(URL)
            continue
        result = detect_hand(frame)
        shape = to_shape(result)
        latest["result"] = shape
        latest["detail"] = f"펴진 손가락 {count_fingers(result)}개"
        if shape != before:
            save_event(shape)
            before = shape
        if show(frame, result):
            break
    cap.release()
    cv2.destroyAllWindows()


def analyze_image(frame, save_path):
    """사진 한 장을 판독하고 뼈대 그린 사진을 저장한다.
    입력: frame, 저장 경로 → 반환: {'result', 'detail'} (CSV에도 'upload'로 기록)"""
    result = detect_hand(frame)
    shape = to_shape(result)
    draw(frame, result)
    cv2.imwrite(str(save_path), frame)
    save_event(shape, "upload")
    return {"result": shape, "detail": f"펴진 손가락 {count_fingers(result)}개"}


def analyze():
    """카메라가 갱신한 최신 결과를 돌려준다.
    반환: latest의 복사본 {'result', 'detail'}"""
    return dict(latest)


def read_records():
    """events.csv를 읽어 기록 목록으로 바꾼다.
    반환: [{'time', 'camera', 'value'}, ...] (3칸 아닌 줄은 건너뜀)"""
    rows = []
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as csv_file:
        for fields in csv.reader(csv_file):
            if len(fields) == 3:
                rows.append({"time": fields[0], "camera": fields[1], "value": fields[2]})
    return rows


if not CSV_PATH.exists():
    CSV_PATH.write_text("", encoding="utf-8")

# d50_stream.py : 카메라를 계속 읽으며 판독하고, 웹으로 보낼 JPEG 을 준비한다
import csv
import threading
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from d50_analyzer import CSV_PATH, MODEL_PATH, SHAPES, count_fingers

CAMERA = "http://192.168.1.223/stream"   # ESP32 카메라 (d46에서 쓰던 주소)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

latest = {"result": "준비 중", "detail": "카메라를 켜는 중", "jpeg": None}
lock = threading.Lock()
started = False


def draw(frame, hand):
    """프레임 위에 손 마디 점(초록)과 뼈대 선(파랑)을 그린다.
    입력: frame, 손 마디 21개 → 반환 없음 (frame을 직접 바꿈)"""
    h, w = frame.shape[:2]
    points = [(int(p.x * w), int(p.y * h)) for p in hand]
    for a, b in CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 0, 0), 2)
    for point in points:
        cv2.circle(frame, point, 3, (0, 255, 0), -1)


def save_event(shape):
    """판독한 모양을 events.csv 맨 아래에 한 줄 추가한다.
    입력: shape(바위/가위/보) → 저장: [시각, 카메라, 모양]"""
    with CSV_PATH.open("a", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([time.strftime("%H:%M:%S"), "cam1", shape])


def camera_loop():
    """카메라를 계속 읽고 판독해 latest(결과+JPEG)를 갱신한다.
    모양이 바뀔 때만 CSV에 기록, 연결이 끊기면 1초 뒤 다시 연결 (무한 반복)"""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(CAMERA)
    before = None
    while True:
        ok, frame = cap.read()
        if not ok:
            with lock:
                latest.update(result="연결 실패", detail="카메라를 확인해 주세요")
            time.sleep(1)
            cap.release()
            cap = cv2.VideoCapture(CAMERA)
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            count = count_fingers(hand)
            shape = SHAPES.get(count, "모름")
            detail = f"펴진 손가락 {count}개 (엄지 제외)"
            draw(frame, hand)
        else:
            shape, detail = "판독 불가", "손을 찾지 못했습니다."

        if shape != before:          # 모양이 바뀔 때만 기록
            save_event(shape)
            before = shape

        _, jpg = cv2.imencode(".jpg", frame)
        with lock:
            latest.update(result=shape, detail=detail, jpeg=jpg.tobytes())


def start():
    """카메라 스레드를 딱 한 번만 출발시킨다.
    여러 번 불러도 안전 (이미 켜졌으면 그냥 돌아감)"""
    global started
    with lock:
        if started:
            return
        started = True
    threading.Thread(target=camera_loop, daemon=True).start()


def frames():
    """최신 JPEG를 0.05초마다 이어 보내 영상처럼 보이게 한다.
    반환: MJPEG 조각을 끝없이 내주는 제너레이터"""
    while True:
        with lock:
            jpeg = latest["jpeg"]
        if jpeg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        time.sleep(0.05)


def status():
    """최신 판독 결과만 안전하게(자물쇠) 꺼낸다.
    반환: {'result': 모양, 'detail': 설명}"""
    with lock:
        return {"result": latest["result"], "detail": latest["detail"]}

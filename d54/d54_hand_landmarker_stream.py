# d54_hand_landmarker_stream.py : 휴대폰 카메라 영상에서 가위바위보를 판독해 웹으로 보낸다
from pathlib import Path

import cv2
import mediapipe as mp
from flask import Flask, Response, render_template
from mediapipe.tasks.python import BaseOptions, vision

app = Flask(__name__)
STREAM_URL = "http://{address}/video"
cameras = {"내카메라": "192.168.1.233:8080"}
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

FINGER_PAIRS = [(8, 6), (12, 10), (16, 14), (20, 18)]
SHAPES = {0: "Rock", 2: "Scissors", 4: "Paper"}   # cv2.putText는 한글을 못 써서 영어로
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def count_fingers(hand):
    """손가락 끝이 마디보다 위에 있는 검지~새끼의 개수를 센다."""
    count = 0
    for tip, joint in FINGER_PAIRS:
        if hand[tip].y < hand[joint].y:
            count += 1
    return count


def draw(frame, hand):
    """프레임 위에 손 마디 점(초록)과 뼈대 선(파랑)을 그린다."""
    h, w = frame.shape[:2]
    points = [(int(p.x * w), int(p.y * h)) for p in hand]
    for a, b in CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 0, 0), 2)
    for point in points:
        cv2.circle(frame, point, 3, (0, 255, 0), -1)


def detect(detector, frame):
    """프레임에서 손을 찾아 뼈대와 판독 결과 글자를 그린다."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        shape = SHAPES.get(count_fingers(hand), "Unknown")
        draw(frame, hand)
    else:
        shape = "No hand"
    cv2.putText(frame, shape, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)


def video_frames(capture):
    """카메라에서 장면을 읽고 판독한 뒤 JPEG 부분으로 내보낸다."""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            detect(detector, frame)

            encoded, buffer = cv2.imencode('.jpg', frame)
            if not encoded:
                break

            jpeg = buffer.tobytes()
            length = f"Content-Length: {len(jpeg)}\r\n".encode("ascii")
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + length
                + b"\r\n"
                + jpeg
                + b"\r\n"
            )


@app.route("/")
def home():
    return render_template("one.html", names=sorted(cameras))


@app.route("/video/<name>")
def video(name):
    if name not in cameras:
        return "등록되지 않은 카메라 입니다.", 404

    capture = cv2.VideoCapture(STREAM_URL.format(address=cameras[name]))
    if not capture.isOpened():
        return "카메라를 열지 못했습니다. 휴대폰 앱과 IP를 확인하세요.", 502

    response = Response(
        video_frames(capture),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    response.call_on_close(capture.release)
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080)

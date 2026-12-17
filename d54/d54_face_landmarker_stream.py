# d54_face_landmarker_stream.py : 여러 카메라에서 얼굴을 찾아 관제 화면으로 보낸다
import re
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
from flask import Flask, Response, jsonify, render_template, request
from mediapipe.tasks.python import BaseOptions, vision

app = Flask(__name__)
MODEL_PATH = Path(__file__).with_name("face_landmarker.task")
NAME_RULE = re.compile(r"^[\w가-힣 -]{1,20}$")   # 글자·숫자·_·공백·- 만, 20자 이하

# 카메라 이름 → 스트림 전체 주소 (화면에서 추가/제거)
cameras = {"내카메라": "http://192.168.1.233:8080/video"}
# 카메라별 최신 상태 (관제 화면이 1초마다 물어봄)
status = {name: {"online": False, "faces": 0, "updated": None} for name in cameras}
lock = threading.Lock()


def draw(frame, faces):
    """얼굴마다 점(초록)과 네모 칸(빨강), 번호를 그린다."""
    h, w = frame.shape[:2]
    for i, face in enumerate(faces, start=1):
        points = [(int(p.x * w), int(p.y * h)) for p in face]
        for point in points:
            cv2.circle(frame, point, 1, (0, 255, 0), -1)
        xs = [x for x, _ in points]
        ys = [y for _, y in points]
        cv2.rectangle(frame, (min(xs), min(ys)), (max(xs), max(ys)), (0, 0, 255), 2)
        cv2.putText(frame, f"FACE {i}", (min(xs), min(ys) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


def detect(detector, frame):
    """프레임에서 얼굴을 찾아 그리고, 찾은 얼굴 수를 돌려준다."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    draw(frame, result.face_landmarks)
    return len(result.face_landmarks)


def set_status(name, **values):
    """카메라 상태를 자물쇠를 걸고 바꾼다 (이미 지운 카메라는 무시)."""
    with lock:
        if name in status:
            status[name].update(values)


def is_registered(name):
    with lock:
        return name in cameras


def video_frames(name, capture):
    """카메라 장면을 읽고 얼굴을 판독한 뒤 JPEG 부분으로 내보낸다.
    카메라가 목록에서 지워지면 스스로 멈춘다."""
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=4,
    )
    try:
        with vision.FaceLandmarker.create_from_options(options) as detector:
            while is_registered(name):
                ok, frame = capture.read()
                if not ok:
                    break

                faces = detect(detector, frame)
                set_status(name, online=True, faces=faces, updated=time.strftime("%H:%M:%S"))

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
    finally:
        set_status(name, online=False, faces=0)


@app.route("/")
def home():
    return render_template("control.html")


@app.route("/video/<name>")
def video(name):
    with lock:
        url = cameras.get(name)
    if url is None:
        return "등록되지 않은 카메라 입니다.", 404

    capture = cv2.VideoCapture(url)
    if not capture.isOpened():
        return "카메라를 열지 못했습니다. 주소와 카메라 전원을 확인하세요.", 502

    response = Response(
        video_frames(name, capture),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    response.call_on_close(capture.release)
    return response


@app.route("/status")
def camera_status():
    """모든 카메라의 상태를 JSON으로 돌려준다 (주소는 보내지 않음)."""
    with lock:
        return jsonify(status)


@app.route("/cameras", methods=["POST"])
def add_camera():
    """이름과 스트림 주소를 받아 카메라를 추가한다."""
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    url = str(data.get("url", "")).strip()

    if not NAME_RULE.match(name):
        return jsonify(error="이름은 글자·숫자·공백·-·_ 로 20자 이하만 됩니다."), 400
    if not re.match(r"^https?://[^\s/]+(/\S*)?$", url):
        return jsonify(error="주소는 http://IP:포트/경로 형식이어야 합니다."), 400

    with lock:
        if name in cameras:
            return jsonify(error="같은 이름의 카메라가 이미 있습니다."), 409
        cameras[name] = url
        status[name] = {"online": False, "faces": 0, "updated": None}
    return jsonify(ok=True), 201


@app.route("/cameras/<name>", methods=["DELETE"])
def remove_camera(name):
    """카메라를 목록에서 지운다. 돌고 있던 영상은 다음 장면에서 멈춘다."""
    with lock:
        if name not in cameras:
            return jsonify(error="없는 카메라입니다."), 404
        del cameras[name]
        del status[name]
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080, threaded=True)

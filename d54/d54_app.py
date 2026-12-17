# d54_app.py
import cv2
from pathlib import Path
from flask import Flask, Response, render_template, abort

app = Flask(__name__)
STREAM_URL = "http://{address}/video"
cameras = {"내카메라": "192.168.1.233:8080"}
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

def video_frames(capture):
    """카메라에서 장면을 한 장씩 읽어 JPEG 부분으로 내보낸다."""
    while True:
        ok, frame = capture.read()
        if not ok:
            break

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
        return "카메라를 열지 못했습니다. IP 와 보드 전원을 확인하세요..", 502

    response = Response(
        video_frames(capture),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    response.call_on_close(capture.release)
    return response

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080)
    # app.run(host="0.0.0.0", port=5050)

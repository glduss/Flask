from flask import Flask, render_template
import threading
import time
import cv2
import numpy as np
from flask import request
from d50_analyzer import analyze, read_records, camera_loop, analyze_image

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', title="내 AI 판독 페이지")

@app.route('/about')
def about():
    return render_template('about.html', title="이 페이지는 무엇인가")

@app.route('/result')
def result():
    return render_template('result.html', title="판독 결과", data=analyze())

@app.route('/records')
def records():
    return render_template("records.html", title="기록 보기", rows=read_records())

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    data = None
    if request.method == 'POST':
        file = request.files.get('photo')
        if file and file.filename:
            # 올린 파일(바이트) → OpenCV 사진으로 바꾸기
            frame = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                data = {"result": "오류", "detail": "사진 파일이 아니에요"}
            else:
                data = analyze_image(frame, "static/upload_result.jpg")
                data["img"] = f"/static/upload_result.jpg?t={time.time()}"  # 캐시 방지
    return render_template('upload.html', title="사진으로 판독", data=data)

if __name__ == "__main__":
    # 맥에서는 imshow 창이 메인에서만 뜬다 → Flask 를 스레드(뒤)로 보낸다
    threading.Thread(
        target=lambda: app.run(port=5050, debug=True, use_reloader=False),
        daemon=True,
    ).start()
    camera_loop()   # 메인: 카메라 + 창. ESC 누르면 서버도 같이 꺼진다

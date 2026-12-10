# d50_app.py
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Flask, Response, jsonify, render_template, request

from d50_analyzer import InvalidPhoto, analyze, read_records
import d50_stream

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
UPLOAD_DIR = Path(__file__).with_name("uploads")
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}


@app.route("/")
def home():
    """첫 화면(/)을 보여준다.
    입력: 없음 → 반환: index.html 화면"""
    return render_template("index.html", title="내 AI 판독 페이지")


@app.route("/about")
def about():
    """소개 페이지(/about)를 보여준다.
    입력: 없음 → 반환: about.html 화면"""
    return render_template("about.html", title="이 페이지는 무엇인가")


@app.route("/records")
def records():
    """events.csv 기록을 표로 보여준다.
    입력: 없음 → 반환: records.html (rows=기록 목록)"""
    rows = read_records()
    return render_template("records.html", title="기록 보기", rows=rows)


@app.route("/upload")
def upload():
    """사진 올리기 화면을 보여준다.
    입력: 없음 → 반환: upload.html"""
    return render_template("upload.html", title="사진 올리기")


@app.errorhandler(413)
def too_large(error):
    """5 MiB 넘는 요청(413 오류)을 받으면 안내 문구를 보여준다.
    입력: 오류 정보 → 반환: upload.html + 오류 문구, 상태코드 413"""
    message = "사진이 포함된 요청은 5 MiB 이하여야 합니다. 더 작은 사진을 골라 주세요."
    return render_template("upload.html", title="사진 올리기", error=message), 413


@app.route("/result", methods=["GET", "POST"])
def result():
    """GET: 실시간 카메라 판독 화면 / POST: 올린 사진을 판독한다.
    잘못된 파일이면 upload.html + 400, 성공하면 result.html (data=결과)"""
    if request.method == "GET":
        d50_stream.start()
        return render_template("result.html", title="판독 결과", live=True)

    photo = request.files.get("image")
    if not photo or not photo.filename:
        message = "사진 파일을 선택해 주세요."
        return render_template("upload.html", title="사진 올리기", error=message), 400

    if Path(photo.filename).suffix.lower() not in PHOTO_SUFFIXES:
        message = "JPG 또는 PNG 사진을 골라 주세요."
        return render_template("upload.html", title="사진 올리기", error=message), 400

    UPLOAD_DIR.mkdir(exist_ok=True)
    try:
        with TemporaryDirectory(dir=UPLOAD_DIR) as folder:
            image_path = Path(folder) / "photo"
            photo.save(image_path)
            data = analyze(image_path)
    except InvalidPhoto as error:
        return render_template("upload.html", title="사진 올리기", error=str(error)), 400

    return render_template("result.html", title="판독 결과", data=data)


@app.route("/stream")
def stream():
    """카메라 영상을 브라우저로 끝없이 보낸다(MJPEG).
    입력: 없음 → 반환: 사진이 이어지는 스트림 응답 (카메라 스레드도 켬)"""
    d50_stream.start()
    return Response(d50_stream.frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/live")
def live():
    """지금 실시간 판독 결과를 JSON으로 알려준다.
    입력: 없음 → 반환: {'result': 모양, 'detail': 설명}"""
    return jsonify(d50_stream.status())


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, threaded=True)

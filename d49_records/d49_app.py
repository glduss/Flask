from flask import Flask, render_template
from d49_analyzer import analyze, read_records

app = Flask(__name__)

@app.route('/')
def home():
    """첫 화면(/)을 보여준다.
    입력: 없음 → 반환: index.html 화면"""
    return render_template('index.html', title="내 AI 판독 페이지")

@app.route('/about')
def about():
    """소개 페이지(/about)를 보여준다.
    입력: 없음 → 반환: about.html 화면"""
    return render_template('about.html', title="이 페이지는 무엇인가")

@app.route('/result')
def result():
    """analyze() 결과를 판독 결과 페이지에 보여준다.
    입력: 없음 → 반환: result.html (data=판독 결과)"""
    data = analyze()
    return render_template('result.html', title="판독 결과", data=data)

@app.route('/records')
def records():
    """events.csv 기록을 표로 보여준다.
    입력: 없음 → 반환: records.html (rows=기록 목록)"""
    rows = read_records()
    return render_template("records.html", title="기록 보기", rows=rows)

if __name__ == "__main__":
    app.run(debug=True, port=5050)
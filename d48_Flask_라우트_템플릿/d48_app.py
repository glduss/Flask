from flask import Flask, render_template
from d48_analyzer import analyze

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', title="내 AI 판독 페이지")

@app.route('/about')
def about():
    return render_template('about.html', title="이 페이지는 무엇인가")

@app.route('/result')
def result():
    data = analyze()
    return render_template('result.html', title="판독 결과", data=data)

@app.route('/signup')
def signup():
    return render_template('signup.html', title="회원 가입")

app.run(debug=True, port=5050)
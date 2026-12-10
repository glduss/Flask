from flask import Flask
app = Flask(__name__)

@app.route("/")
def index():
    """첫 화면(/)에 인사 글자를 보여준다.
    반환: 'Hello Flaskbook!' 글자"""
    return "Hello Flaskbook!"


@app.route('/about')
def about():
    """/about 주소에 소개 글자를 보여준다.
    반환: 'This is about' 글자"""
    return 'This is about'

app.run(debug=True, port=5050)
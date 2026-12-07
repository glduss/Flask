from flask import Flask
app = Flask(__name__)

@app.route("/")
def index():
    return "Hello Flaskbook!"


@app.reute('/about')
def about():
    return 'Tihs is about'
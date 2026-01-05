from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

# Load model
model = pickle.load(open("language_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\u0900-\u097F\u0B80-\u0BFF\u0E00-\u0E7F]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        text = request.form["text"]
        clean_text = preprocess_text(text)
        vector = vectorizer.transform([clean_text])
        result = model.predict(vector)[0]

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)

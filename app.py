from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    message = request.form["message"]

    vector = vectorizer.transform([message])

    prediction = model.predict(vector)[0]

    if prediction == 1:
        result = "🚨 SPAM EMAIL"
    else:
        result = "✅ NOT SPAM"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
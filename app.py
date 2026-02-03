from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

# Load trained pipeline (vectorizer + model)
MODEL_PATH = "model/spam_pipeline.pkl"
pipeline = joblib.load(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probability = None
    probability_pct = None
    user_text = ""

    if request.method == "POST":
        user_text = request.form.get("message", "").strip()

        if user_text:
            pred = pipeline.predict([user_text])[0]
            proba = pipeline.predict_proba([user_text])[0]  # [P(ham), P(spam)]

            prediction = "SPAM 🚫" if pred == 1 else "NOT SPAM ✅"
            probability = round(float(proba[1]) * 100, 2)   # spam probability %
            probability_pct = f"{probability}%"

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        probability_pct=probability_pct,
        user_text=user_text
    )

if __name__ == "__main__":
    app.run(debug=True)

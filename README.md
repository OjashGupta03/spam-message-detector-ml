# 📩 Spam Message Detector (ML + Flask)

An end-to-end machine learning project that classifies SMS messages as **Spam** or **Not Spam** using a trained ML model and a Flask web application.

---

## 🚀 Features

- Text preprocessing with `CountVectorizer`
- Multinomial Naive Bayes classifier
- Probability-based prediction
- Flask-powered web UI
- Clean ML pipeline (preprocessing + model bundled)

---

## 🧠 Tech Stack

- Python
- scikit-learn
- Flask
- pandas
- HTML / CSS

---

## 📁 Project Structure

```
spam-message-detector-ml/
├── data/
│   └── spam.csv
├── model/
│   └── spam_pipeline.pkl
├── templates/
│   └── index.html
├── app.py
├── train.py
├── requirements.txt
└── .gitignore
```

---

## ⚙️ How to Run Locally

1. Create and activate a Python virtual environment (recommended):

```bash
python -m venv venv
# Windows (PowerShell)
venv\Scripts\Activate.ps1
# Windows (cmd)
venv\Scripts\activate.bat
# macOS / Linux
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional) Train the model:

```bash
python train.py
```

4. Start the web app:

```bash
python app.py
```

5. Open the app in your browser:

http://127.0.0.1:5000

---

Example

Input: `FREE entry win cash now`

Output: `SPAM` with high probability

---

Notes

- The ML pipeline ensures consistent preprocessing during training and prediction.
- This project is intended for learning and demonstration purposes.

---

✨ Author: Built by Ojash Gupta
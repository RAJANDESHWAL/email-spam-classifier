from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

# =========================================================
# LOAD TRAINED OBJECTS
# =========================================================
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
le = joblib.load("label_encoder.pkl")

# =========================================================
# YOUR PREPROCESSING FUNCTIONS (PASTE FROM NOTEBOOK)
# =========================================================
def replace_urls(text):
    return re.sub(r'https?://\S+|www\.\S+', 'URL', text)

# TODO: Paste remove_punc, apply_corrections, replace_phone, 
# replace_money, replace_shortcode, and lemmatize_message here!

def preprocess_input(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = replace_urls(text)
    # text = remove_punc(text)
    # text = apply_corrections(text)
    # text = replace_phone(text)
    # text = replace_money(text)
    # text = replace_shortcode(text)
    # text = lemmatize_message(text)
    return text

def predict_spam(sentence):
    clean_text = preprocess_input(sentence)
    vectorized_text = tfidf.transform([clean_text])
    prediction = model.predict(vectorized_text)
    final_label = le.inverse_transform(prediction)
    return final_label[0]

# =========================================================
# FLASK ROUTES
# =========================================================
@app.route("/", methods=["GET", "POST"])
def home():
    prediction_result = None
    user_message = ""

    if request.method == "POST":
        user_message = request.form.get("message", "")
        
        if user_message.strip():
            # Get prediction from your ML pipeline
            prediction_result = predict_spam(user_message)

    return render_template("index.html", result=prediction_result, message=user_message)

if __name__ == "__main__":
    app.run(debug=True)
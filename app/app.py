import streamlit as st
import pandas as pd
import re
from nltk.corpus import stopwords
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

data = {
    "text": [
        "This product is amazing and works perfectly",
        "Worst product ever do not buy",
        "Highly recommended very useful",
        "Fake product waste of money",
        "Excellent quality I loved it",
        "Totally useless and bad",
        "Best purchase ever",
        "Do not trust this product",
        "Very good performance",
        "Not worth the price"
    ],
    "label": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

model = LogisticRegression()
model.fit(X, y)

def predict_review(review):
    review_clean = clean_text(review)
    review_vector = vectorizer.transform([review_clean])
    prediction = model.predict(review_vector)

    if prediction[0] == 1:
        return "Real Review ✅"
    else:
        return "Fake Review ❌"

st.set_page_config(page_title="Fake Review Detection", page_icon="🛍️")

st.title("AI-Based Fake Review Detection System")
st.subheader("Check whether a review is Real or Fake")

user_review = st.text_area("Enter a product review:")

if st.button("Predict"):
    if user_review.strip() == "":
        st.warning("Please enter a review first.")
    else:
        result = predict_review(user_review)
        st.success(f"Prediction: {result}")

st.markdown("---")
st.write("Built using Python, NLP, TF-IDF, Logistic Regression, and Streamlit.")
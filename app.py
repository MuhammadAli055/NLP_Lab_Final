import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text


@st.cache_resource
def load_files():
    return joblib.load("sentiment_model.joblib"), joblib.load("tfidf_vectorizer.joblib")


model, vectorizer = load_files()

st.title("Tweet Sentiment Classifier")
st.write("Enter a tweet to predict whether it is positive, neutral or negative.")

text = st.text_area("Tweet", placeholder="I am really happy with the camera!")

if st.button("Predict"):
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    if features.nnz == 0:
        st.warning("No words known to the model. Please try a different or longer sentence.")
    else:
        label = model.predict(features)[0]
        probabilities = pd.Series(model.predict_proba(features)[0], index=model.classes_)
        st.subheader(f"Predicted category: {label.upper()}")
        st.write(f"Model probability: {probabilities[label]:.1%}")
        st.bar_chart(probabilities)
        st.caption(f"Cleaned text: {cleaned}")

import pickle
from pathlib import Path

import streamlit as st


class SpamPreprocessor:
    """
    Pickle compatibility stub.

    Your `model.pkl` was trained with a custom preprocessor class named
    `SpamPreprocessor` stored under the `__main__` module. Streamlit runs the app
    as `__main__`, so this class lets `pickle.load` succeed.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # The pickle appears to be stateless; pipeline expects a list of raw texts.
        return X

    def fit_transform(self, X, y=None):
        return self.transform(X)


# Ensure the unpickler can resolve `__main__.SpamPreprocessor`.
import __main__ as _main

SpamPreprocessor.__module__ = "__main__"
_main.SpamPreprocessor = SpamPreprocessor


@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing {model_path}")
    with model_path.open("rb") as f:
        model = pickle.load(f)
    return model


st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")
st.title("SMS Spam Detector")
st.write("Paste an SMS message below and the model will predict whether it is spam or ham.")

message = st.text_area("SMS message", height=140, placeholder="Type or paste an SMS message here...")

col1, col2 = st.columns([1, 1])

with col1:
    check = st.button("Check", type="primary")

if check:
    model = load_model()
    text = (message or "").strip()

    if not text:
        st.warning("Please enter an SMS message.")
    else:
        pred = int(model.predict([text])[0])  # 0=ham, 1=spam
        probs = model.predict_proba([text])[0]  # [ham, spam]
        ham_prob = float(probs[0])
        spam_prob = float(probs[1])

        if pred == 1:
            confidence = spam_prob
            st.error(f"**Spam** — {confidence * 100:.1f}% confident this is spam")
        else:
            confidence = ham_prob
            st.success(f"**Ham** — {confidence * 100:.1f}% confident this is ham")

        st.caption(
            f"Model probabilities — ham: {ham_prob * 100:.1f}%, spam: {spam_prob * 100:.1f}%"
        )


import html

import joblib
import streamlit as st

from preprocess import clean_text

st.set_page_config(page_title="Sentiment Studio", page_icon="💎", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&family=Manrope:wght@400;500;700&display=swap');

.stApp {background: radial-gradient(ellipse 90% 55% at 50% -5%, #3b2a63 0%, #17122b 55%, #100c20 100%);}
header[data-testid="stHeader"] {background: transparent;}
footer {visibility: hidden;}
.block-container {max-width: 760px; padding-top: 4rem; padding-bottom: 4rem;}
.stApp, .stApp p, .stApp label, .stApp button, .stApp textarea {font-family: 'Manrope', sans-serif; color: #f3eefc;}

.hero {text-align: center; margin-bottom: 2.2rem;}
.hero h1 {font-family: 'Fraunces', Georgia, serif; font-weight: 400; font-size: clamp(2.5rem, 8vw, 4.2rem);
          line-height: 1.05; color: #f7e7c6; margin: 0 0 .8rem; padding: 0;}
.hero p {color: #bcb2d6; font-size: 1.05rem;}

[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stTextArea"] [data-baseweb="base-input"] {background: transparent; border: none;}
[data-testid="stTextArea"] textarea {background: rgba(255,255,255,.05); border: 1px solid rgba(247,231,198,.25);
    border-radius: 18px; padding: 1.1rem 1.2rem; font-size: 1.08rem; caret-color: #f7e7c6;}
[data-testid="stTextArea"] textarea:focus {border-color: #f7e7c6; box-shadow: 0 0 0 4px rgba(247,231,198,.12);}
[data-testid="stTextArea"] textarea::placeholder {color: #8d83a8;}

.stButton button {width: 100%; border-radius: 999px; background: rgba(255,255,255,.04);
    border: 1px solid rgba(255,255,255,.14); padding: .55rem 1rem; transition: border-color .2s, background .2s;}
.stButton button:hover {border-color: #f7e7c6; background: rgba(247,231,198,.1);}
.stButton button[kind="primary"] {background: linear-gradient(100deg, #f7e7c6, #d9b36c); border: none; padding: .85rem 1rem;}
.stButton button[kind="primary"] p {color: #1b1430; font-weight: 700; font-size: 1.02rem;}
.stButton button:focus-visible {outline: 2px solid #f7e7c6; outline-offset: 3px;}

.card {margin-top: 1.6rem; padding: 2rem; border-radius: 28px; background: rgba(255,255,255,.05);
       border: 1px solid rgba(255,255,255,.12); box-shadow: 0 30px 70px -30px var(--tone);}
.verdict {font-family: 'Fraunces', Georgia, serif; font-size: clamp(2.4rem, 8vw, 3.4rem); color: var(--tone); line-height: 1.1;}
.sure {color: #bcb2d6; margin-bottom: 1.8rem;}
.spectrum {position: relative; height: 8px; border-radius: 9px;
           background: linear-gradient(90deg, #ff7a90, #b7a6ff 50%, #5fe0b0);}
.marker {position: absolute; top: 50%; width: 22px; height: 22px; border-radius: 50%; background: #fff;
         border: 5px solid var(--tone); transform: translate(-50%, -50%);}
.ends {display: flex; justify-content: space-between; color: #9c92b8; font-size: .8rem; margin: .7rem 0 1.6rem;}
.row {display: grid; grid-template-columns: 80px 1fr 56px; gap: 14px; align-items: center; margin: .7rem 0; font-size: .92rem;}
.track {height: 6px; border-radius: 9px; background: rgba(255,255,255,.09);}
.fill {height: 100%; border-radius: 9px;}
.row span:last-child {text-align: right;}
.cleaned {margin-top: 1.4rem; color: #9c92b8; font-size: .85rem; overflow-wrap: anywhere;}
.note {margin-top: 1.4rem; padding: 1.1rem 1.3rem; border-radius: 16px; border: 1px solid #d9b36c; color: #f7e7c6;}
</style>
"""

TONES = {"positive": "#5fe0b0", "neutral": "#b7a6ff", "negative": "#ff7a90"}

EXAMPLES = {
    "Happy tweet": "I am really happy with the camera, it was excellent!",
    "Unhappy tweet": "Terrible experience overall with the food.",
    "Plain question": "I have a question regarding the movie.",
}


@st.cache_resource
def load_files():
    return joblib.load("sentiment_model.joblib"), joblib.load("tfidf_vectorizer.joblib")


def use_example(sentence):
    st.session_state.tweet = sentence


def result_card(probs, cleaned):
    label = max(probs, key=probs.get)
    # 0% = fully negative, 100% = fully positive
    position = 50 + 50 * (probs["positive"] - probs["negative"])
    rows = "".join(
        f'<div class="row"><span>{name.title()}</span><div class="track">'
        f'<div class="fill" style="width:{probs[name]:.1%};background:{colour}"></div></div>'
        f'<span>{probs[name]:.1%}</span></div>'
        for name, colour in TONES.items()
    )
    return (
        f'<div class="card" style="--tone:{TONES[label]}">'
        f'<div class="verdict">{label.title()}</div>'
        f'<div class="sure">Model probability {probs[label]:.1%}</div>'
        f'<div class="spectrum"><div class="marker" style="left:{position:.1f}%"></div></div>'
        '<div class="ends"><span>Negative</span><span>Neutral</span><span>Positive</span></div>'
        f'{rows}<div class="cleaned">Text read by the model: {html.escape(cleaned)}</div></div>'
    )


model, vectorizer = load_files()

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>Sentiment Studio</h1>'
    "<p>Write a tweet and see whether it reads as positive, neutral or negative.</p></div>",
    unsafe_allow_html=True,
)

text = st.text_area("Your tweet", key="tweet", height=140, label_visibility="collapsed",
                    placeholder="Type or paste a tweet here")

for column, (name, sentence) in zip(st.columns(3), EXAMPLES.items()):
    column.button(name, on_click=use_example, args=(sentence,))

if st.button("Analyse sentiment", type="primary", use_container_width=True):
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    if not text.strip():
        st.markdown('<div class="note">Type a tweet first, or pick an example.</div>', unsafe_allow_html=True)
    elif features.nnz == 0:
        st.markdown('<div class="note">The model does not know any of these words. Try a different or longer sentence.</div>',
                    unsafe_allow_html=True)
    else:
        probs = dict(zip(model.classes_, model.predict_proba(features)[0]))
        st.markdown(result_card(probs, cleaned), unsafe_allow_html=True)

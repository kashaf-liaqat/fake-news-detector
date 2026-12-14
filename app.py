import joblib
import numpy as np
import streamlit as st

from src.preprocess import clean_text, strip_dateline

st.set_page_config(page_title="Fake News Detector", page_icon="📰")


@st.cache_resource
def load_model():
    return joblib.load("models/baseline.joblib")


model = load_model()
tfidf = model.named_steps["tfidf"]
clf = model.named_steps["clf"]
feature_names = np.array(tfidf.get_feature_names_out())

st.title("📰 Fake News Detector")
st.caption(
    "TF-IDF + Logistic Regression trained on the ISOT dataset. "
    "It detects whether an article's *style* resembles mainstream wire reporting "
    "or fake/hyperpartisan sites. It does **not** fact-check claims."
)

title = st.text_input("Headline (optional)")
body = st.text_area("Article text", height=250, placeholder="Paste a news article here...")

if st.button("Analyze", type="primary"):
    cleaned = clean_text(title + " " + strip_dateline(body))

    if len(cleaned.split()) < 30:
        st.warning("Please paste at least ~30 words so the model has enough to work with.")
    else:
        p_real = model.predict_proba([cleaned])[0][1]
        p_fake = 1 - p_real

        if p_real >= 0.5:
            st.success(f"Reads like **mainstream wire-style news** ({p_real:.1%} confidence)")
        else:
            st.error(f"Reads like **fake / hyperpartisan-site style** ({p_fake:.1%} confidence)")

        st.progress(float(p_real), text=f"P(real-style) = {p_real:.1%}")

        # which words pushed the decision, and in which direction
        x = tfidf.transform([cleaned]).toarray()[0]
        contrib = x * clf.coef_[0]
        order = np.argsort(contrib)

        fake_idx = [i for i in order[:8] if contrib[i] < 0]
        real_idx = [i for i in order[::-1][:8] if contrib[i] > 0]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Pushed toward FAKE")
            for i in fake_idx:
                st.write(f"• {feature_names[i]}")
        with col2:
            st.subheader("Pushed toward REAL")
            for i in real_idx:
                st.write(f"• {feature_names[i]}")

        st.info(
            "Reminder: this model learned source style. A false claim written in a formal "
            "news tone can be rated 'real', and a true story written in an informal tone "
            "can be rated 'fake'."
        )
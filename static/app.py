import streamlit as st
from transformers import pipeline
import nltk
from nltk.tokenize import sent_tokenize

# Download tokenizer
nltk.download('punkt')

# ✅ Page config
st.set_page_config(page_title="SpellGenie-Autocorrect Tool", layout="centered", page_icon="📝")

# ✅ Load custom CSS
with open("styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ✅ Load model with caching
@st.cache_resource
def load_model():
    return pipeline("text2text-generation", model="vennify/t5-base-grammar-correction")

corrector = load_model()

# ✅ Main content inside styled container
st.markdown('<div class="main-container">', unsafe_allow_html=True)

# Title and subtitle
st.markdown('<h1 class="title">📝 SpellGenie-Autocorrect Tool</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Instantly improve spelling and grammar in your sentences. Paste your text below and hit "Fix My Sentence".</p>', unsafe_allow_html=True)

# Text input
user_input = st.text_area("✏️ Enter your sentence or paragraph:", height=200)

# Correction button and logic
if st.button("🚀 Fix My Sentence"):
    if not user_input.strip():
        st.warning("⚠️ Please enter a sentence to correct.")
    else:
        with st.spinner("🔧 Correcting..."):
            try:
                # Split into sentences for better correction
                sentences = sent_tokenize(user_input.strip())
                corrected_sentences = []

                for sentence in sentences:
                    formatted_input = "grammar: " + sentence.strip()
                    result = corrector(formatted_input, max_length=128, clean_up_tokenization_spaces=True)
                    corrected = result[0]["generated_text"]
                    corrected_sentences.append(corrected)

                final_output = " ".join(corrected_sentences)

                st.success("✅ Corrected Text:")
                st.write(final_output)

            except Exception as e:
                st.error("❌ Something went wrong during correction.")
                st.exception(e)

# Close the container
st.markdown('</div>', unsafe_allow_html=True)


#  IMPORTS

import streamlit as st
import numpy as np
import os
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences



# LOAD MODELS & TOKENIZER

@st.cache_resource  # caches models in memory, only loads once per session
def load_models(model_dir="models"):
    # Load caption generation model
    caption_model = load_model(os.path.join(model_dir, "model.keras"))

    # Load CNN feature extractor
    feature_extractor = load_model(os.path.join(model_dir, "feature_extractor.keras"))

    # Load tokenizer
    with open(os.path.join(model_dir, "tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)

    return caption_model, feature_extractor, tokenizer


caption_model, feature_extractor, tokenizer = load_models()
index_word = tokenizer.index_word
max_length = 35  # same as training


# CAPTION GENERATION FUNCTION

def generate_caption(image, max_length=max_length, img_size=224):
    """
    Generate a caption for a given uploaded image.
    """
    # Load and preprocess image
    img = load_img(image, target_size=(img_size, img_size))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Extract features ONCE
    feature = feature_extractor.predict(img, verbose=0)

    # Generate caption word by word
    in_text = "startseq"
    for _ in range(max_length):
        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq = pad_sequences([seq], maxlen=max_length)
        yhat = caption_model.predict([feature, seq], verbose=0)
        yhat_index = np.argmax(yhat)
        word = index_word.get(yhat_index)
        if word is None:
            break
        in_text += " " + word
        if word == "endseq":
            break

    caption = in_text.replace("startseq", "").replace("endseq", "").strip()
    return caption



# STREAMLIT UI

st.title("Image Caption Generator ")

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption='Uploaded Image', use_container_width=True)

    # Generate caption
    with st.spinner("Generating caption..."):
        caption = generate_caption(uploaded_file)

    st.success("Caption Generated!")
    st.write(f"**Caption:** {caption}")

    # streamlit run main.py



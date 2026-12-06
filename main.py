import streamlit as st

from transformers import pipeline

# Application title
st.title("AI Sentiment Analysis")

st.write(
    "Analyze whether your sentence is Positive or Negative "
    "using a pretrained NLP model."
)

# Load pretrained model
@st.cache_resource
def load_model():

    model = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

    return model


sentiment_model = load_model()

# Get user input
text = st.text_area(
    "Enter your sentence:"
)

# Analyze button
if st.button("Analyze Sentiment"):

    if text.strip():

        # Predict sentiment
        result = sentiment_model(text)[0]

        label = result["label"]
        confidence = result["score"]

        # Display output
        st.subheader("Analysis Result")

        st.write("Sentiment:", label)

        st.write(
            "Confidence:",
            round(confidence * 100, 2),
            "%"
        )

        if label == "POSITIVE":

            st.success("This sentence expresses positive sentiment!")

        else:

            st.error("This sentence expresses negative sentiment!")

    else:

        st.warning("Please enter some text.")
import streamlit as st
import joblib
st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="centered"
)
model = joblib.load("model/spam_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")
st.title("📧 Email Spam Detection")
st.write("Enter an email or SMS message below.")
message = st.text_area("Message")
if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:
        message_vector = vectorizer.transform([message])
        prediction = model.predict(message_vector)
        probability = model.predict_proba(message_vector)
        confidence = probability.max() * 100
        if prediction[0] == 1:
            st.error("🚨 Spam Message")
        else:
            st.success("✅ Not Spam")

        st.info(f"Confidence: {confidence:.2f}%")
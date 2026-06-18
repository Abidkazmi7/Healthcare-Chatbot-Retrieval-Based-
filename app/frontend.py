import streamlit as st
import requests
import speech_recognition as sr

API_URL = "http://127.0.0.1:8000/chat"

st.title("🩺 Voice-Based Medical Assistant")

# Voice Input
audio_file = st.audio_input("🎤 Speak your symptoms")

if audio_file is not None:
    st.audio(audio_file)

    recognizer = sr.Recognizer()

    with sr.AudioFile(audio_file) as source:
        audio = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio)
        st.success(f"Recognized Symptoms: {text}")

        # Call FastAPI
        response = requests.post(
            API_URL,
            json={"message": text}
        )

        data = response.json()

        top_matches = data["top_matches"]

        # -------------------------
        # BEST MATCH (Rank 1)
        # -------------------------
        best = top_matches[0]

        st.subheader("🧠 Possible Condition")

        st.markdown(f"""
        **Condition:** {best['focus_area']}  
        **Score:** {best['score']:.4f}  

        **Description:**  
        {best['answer']}
        """)

        # -------------------------
        # OTHER MATCHES (Rank 2 & 3)
        # -------------------------
        st.subheader("📌 Other Possible Conditions")

        for item in top_matches[1:]:
            with st.container():
                st.markdown(f"""
                **Condition:** {item['focus_area']}  
                **Score:** {item['score']:.4f}  
                """)

                with st.expander("View details"):
                    st.write(item["answer"])

    except Exception as e:
        st.error(f"Error: {str(e)}")
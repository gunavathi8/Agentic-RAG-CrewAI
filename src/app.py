import streamlit as st
from crew import AgenticRAGCrew
from dotenv import load_dotenv
import os

def main():
    load_dotenv()
    st.title("🤖Agentic RAG Chatbot")
    st.write("Upload a PDF or enter the web url to start chatting about its content.")

    #Initialize session state
    if 'crew' not in st.session_state:
        st.session_state.crew = AgenticRAGCrew()
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    # Input section
    input_type = st.radio("Select input type:" ["PDF Upload", "Web URL"])
    input_data = None

    if input_type == "PDF Upload":
        uploaded_file = st.file_uploader("Uplaod a PDF", type="pdf")
        if uploaded_file:
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.read())
            input_data = "temp.pdf"
    else:
        input_data = st.text_input("Enter the Web URL: ")

    if st.button("Process Input") and input_data:
        with st.spinner("Processing input..."):
            result = st.session_state.crew.process_document(input_data)
            st.success(result)
        if input_data == "PDF Upload":
            os.remove("temp.pdf")

    # Chat session
    st.subheader("Chat with the Bot 🤖")    
    user_query = st.text_input("Your Query:", key="user_query")
    if st.button("Send") and user_query:
        response = st.session_state.crew.answer_query(user_query)
        st.session_state.chat_history.append(("You", user_query))
        st.session_state.chat_history.append(("Bot", response))

    # Display the Chat History
    for sender, message in st.session_state.chat_history:
        st.write(f"**{sender}:** {message}")

if __name__ == "__main__":
    main()
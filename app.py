import streamlit as st
from rag import get_answer_with_ollama as get_answer

st.set_page_config(page_title="AI Chatbot", layout="centered")

# Custom CSS
st.markdown("""
<style>

/* Remove default Streamlit styling */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 8px 0px !important;
    align-items: flex-start !important;
}

/* Keep avatar aligned properly */
[data-testid="stChatMessageAvatar"] {
    margin-top: 5px;
}

/* USER MESSAGE */
.user-msg {
    background-color: #e5e5e5;
    color: black;
    padding: 10px 14px;
    border-radius: 12px;
    display: inline-block;
    max-width: 75%;
    word-wrap: break-word;
}

/* BOT MESSAGE */
.bot-msg {
    color: black;
    padding-top: 8px;
    display: inline-block;
    max-width: 75%;
    word-wrap: break-word;
}

/* Text size */
.stMarkdown {
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

st.title("Data Science Chatbot")

# Store messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show old messages
for message in st.session_state.messages:

    avatar = "👤" if message["role"] == "user" else "🤖"

    with st.chat_message(message["role"], avatar=avatar):

        if message["role"] == "user":
            st.markdown(
                f'<div class="user-msg">{message["content"]}</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="bot-msg">{message["content"]}</div>',
                unsafe_allow_html=True
            )

# Input box
user_input = st.chat_input("Type your question here...")

if user_input:

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Show user message
    with st.chat_message("user", avatar="👤"):

        st.markdown(
            f'<div class="user-msg">{user_input}</div>',
            unsafe_allow_html=True
        )

    # Assistant response
    with st.chat_message("assistant", avatar="🤖"):

        with st.spinner("Thinking..."):

            response = get_answer(user_input)

            st.markdown(
                f'<div class="bot-msg">{response}</div>',
                unsafe_allow_html=True
            )

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
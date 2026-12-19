import streamlit as st
from hr_assistant.logger import get_logger
from hr_assistant.pipeline import ask, build_hr_assistant

logger = get_logger(__name__)

ERROR_MESSAGE = "An error occurred! Please try again."

st.set_page_config(page_title="HR Policy Assistant", page_icon="🤖")
st.title("🤖 HR Policy Assistant")
st.caption("Ask me anything about the company HR policy document.")


@st.cache_resource(show_spinner="Setting up the assistant (only happens once)...")
def get_agent():
    return build_hr_assistant()


agent = get_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "draft_question" not in st.session_state:
    st.session_state.draft_question = ""
if "last_error" not in st.session_state:
    st.session_state.last_error = None


def run_question(prompt: str) -> None:
    cleaned = prompt.strip()
    if not cleaned:
        return

    logger.info("=== Streamlit running : new question received ===")
    st.session_state.last_error = None

    with st.chat_message("user"):
        st.markdown(cleaned)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask(agent, cleaned)

        if answer == ERROR_MESSAGE:
            logger.warning("Agent returned error fallback for question: '%s'", cleaned)
            st.session_state.draft_question = cleaned
            st.session_state.last_error = answer
            st.error(answer)
            return

        st.markdown(answer)

    st.session_state.messages.append({"role": "user", "content": cleaned})
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.draft_question = ""


# Show the past conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Retry box if the previous question failed
if st.session_state.draft_question:
    st.warning(st.session_state.last_error or ERROR_MESSAGE)
    with st.form("retry_question_form", clear_on_submit=False):
        edited_question = st.text_area(
            "Edit and retry your question:",
            value=st.session_state.draft_question,
            height=80,
        )
        col1, col2 = st.columns([1, 5])
        retry_clicked = col1.form_submit_button("Try again")
        discard_clicked = col2.form_submit_button("Discard")

    if discard_clicked:
        st.session_state.draft_question = ""
        st.session_state.last_error = None
        st.rerun()

    if retry_clicked:
        run_question(edited_question)
        if not st.session_state.draft_question:
            st.rerun()

# Get a new question from the user
question = st.chat_input("Ask a question about HR policy...")
if question:
    run_question(question)
    if not st.session_state.draft_question:
        st.rerun()
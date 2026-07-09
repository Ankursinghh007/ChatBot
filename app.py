import streamlit as st
from google import genai
from bs4 import BeautifulSoup
from pathlib import Path
import re


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Samsung Washing Machine Assistant",
    page_icon="🧺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.stApp {
    background:
        radial-gradient(circle at top left, #172554 0%, transparent 28%),
        radial-gradient(circle at bottom right, #1e3a8a 0%, transparent 25%),
        linear-gradient(135deg, #020617 0%, #0f172a 55%, #111827 100%);
}

.hero {
    text-align: center;
    padding: 25px 15px 35px 15px;
}

.hero-icon {
    font-size: 3.8rem;
    line-height: 1;
}

.hero-title {
    font-size: clamp(2.2rem, 5vw, 3.7rem);
    font-weight: 800;
    line-height: 1.2;
    margin-top: 15px;
}

.hero-subtitle {
    color: #94a3b8;
    font-size: 1.08rem;
    margin-top: 12px;
}

.info-card {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 22px;
    box-shadow: 0 10px 35px rgba(0, 0, 0, 0.20);
}

.info-title {
    font-size: 1.35rem;
    font-weight: 700;
    margin-bottom: 8px;
}

.info-text {
    color: #cbd5e1;
    font-size: 1rem;
    line-height: 1.7;
}

.suggestion-title {
    color: #cbd5e1;
    font-size: 1rem;
    font-weight: 600;
    margin-top: 18px;
    margin-bottom: 10px;
}

[data-testid="stChatMessage"] {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 17px;
    padding: 10px;
    margin-bottom: 10px;
}

[data-testid="stSidebar"] {
    background: #080f1e;
}

.stButton > button {
    width: 100%;
    min-height: 3rem;
    border-radius: 12px;
    font-weight: 650;
}

[data-testid="stTextInput"] input {
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 0.9rem;
    padding-top: 35px;
    padding-bottom: 10px;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero-icon {
        font-size: 3rem;
    }

    .hero-title {
        font-size: 2.2rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# FILE PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
HTML_PATH = BASE_DIR / "samsung.htm"


# ============================================================
# LOAD SAMSUNG DOCUMENT
# ============================================================

@st.cache_data
def load_document():

    if not HTML_PATH.exists():
        return None

    with open(
        HTML_PATH,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:
        html_content = file.read()

    soup = BeautifulSoup(
        html_content,
        "html.parser"
    )

    for tag in soup([
        "script",
        "style",
        "svg",
        "noscript",
        "iframe",
        "header",
        "footer",
        "nav"
    ]):
        tag.decompose()

    text = soup.get_text(
        separator=" ",
        strip=True
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text


document_text = load_document()


if document_text is None:
    st.error(
        "samsung.htm file was not found. "
        "Place samsung.htm in the same folder as app.py."
    )
    st.stop()


# ============================================================
# CREATE DOCUMENT CHUNKS
# ============================================================

@st.cache_data
def create_chunks(
    text,
    chunk_size=1800,
    overlap=300
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


document_chunks = create_chunks(document_text)


# ============================================================
# RETRIEVAL FUNCTIONS
# ============================================================

def get_words(text):

    return set(
        re.findall(
            r"\b[a-zA-Z0-9]{2,}\b",
            text.lower()
        )
    )


def retrieve_context(
    question,
    chunks,
    top_k=5
):

    question_words = get_words(question)

    scored_chunks = []

    for chunk in chunks:

        chunk_words = get_words(chunk)

        matching_words = question_words.intersection(
            chunk_words
        )

        score = len(matching_words)

        if score > 0:
            scored_chunks.append(
                (score, chunk)
            )

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    selected_chunks = [
        chunk
        for score, chunk
        in scored_chunks[:top_k]
    ]

    return "\n\n---\n\n".join(selected_chunks)


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(
    question,
    api_key
):

    context = retrieve_context(
        question,
        document_chunks
    )

    if not context:
        return (
            "I could not find information related to your "
            "question in the available support information."
        )

    client = genai.Client(
        api_key=api_key
    )

    prompt = f"""
You are a Samsung Washing Machine Support Assistant.

Answer the user's question using ONLY the support information
provided below.

STRICT RULES:

1. Use only the provided support information.

2. Do not use outside knowledge.

3. Do not invent washing modes, settings, temperatures,
durations, features, specifications, or troubleshooting steps.

4. If the support information does not contain enough
information to answer the question, say:

"I could not find this information in the available support information."

5. Answer directly and clearly.

6. Use bullet points when useful.

7. Do not mention API providers, AI models, prompts,
documents, retrieval, context, or internal processing.

SUPPORT INFORMATION:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    if response.text:
        return response.text.strip()

    return "Unable to generate an answer."


# ============================================================
# INITIALIZE SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


if "api_key" not in st.session_state:
    st.session_state.api_key = ""


if "assistant_active" not in st.session_state:
    st.session_state.assistant_active = False


if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🧺 Washing Machine Assistant")

    st.caption(
        "Smart Washing Machine Support System"
    )

    st.divider()

    st.subheader("Assistant Status")

    if st.session_state.assistant_active:
        st.success("Assistant Active")

    else:
        st.warning("Assistant Not Activated")

    st.divider()

    st.subheader("Ask About")

    st.write("🧺 Washing Modes")
    st.write("👕 Fabric Care")
    st.write("⚙️ Cycle Features")
    st.write("🌡️ Washing Settings")
    st.write("📖 Usage Information")

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    if st.session_state.assistant_active:

        if st.button(
            "🔒 Remove API Key",
            use_container_width=True
        ):
            st.session_state.api_key = ""
            st.session_state.assistant_active = False
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()


# ============================================================
# HERO SECTION
# IMPORTANT: Compact HTML prevents literal tags from appearing.
# ============================================================

st.markdown(
    '<div class="hero"><div class="hero-icon">🧺</div><div class="hero-title">Samsung Washing Machine Assistant</div><div class="hero-subtitle">Smart Support for Washing Modes, Fabric Care and Cycle Information</div></div>',
    unsafe_allow_html=True
)


# ============================================================
# API KEY ACTIVATION SECTION
# ============================================================

if not st.session_state.assistant_active:

    st.markdown(
        '<div class="info-card"><div class="info-title">🔑 Activate Assistant</div><div class="info-text">Enter your API key below to activate the washing machine support assistant. After successful activation, you can ask questions related to the available washing machine support information.</div></div>',
        unsafe_allow_html=True
    )

    entered_api_key = st.text_input(
        "API Key",
        type="password",
        placeholder="Enter your API key..."
    )

    activate_button = st.button(
        "Activate Assistant",
        type="primary",
        use_container_width=True
    )

    if activate_button:

        cleaned_api_key = entered_api_key.strip()

        if not cleaned_api_key:

            st.warning(
                "Please enter your API key."
            )

        else:

            with st.spinner(
                "Activating assistant..."
            ):

                try:

                    test_client = genai.Client(
                        api_key=cleaned_api_key
                    )

                    test_response = (
                        test_client.models.generate_content(
                            model="gemini-2.5-flash",
                            contents="Reply only with OK."
                        )
                    )

                    if test_response.text:

                        st.session_state.api_key = (
                            cleaned_api_key
                        )

                        st.session_state.assistant_active = True

                        st.success(
                            "Assistant activated successfully."
                        )

                        st.rerun()

                    else:

                        st.error(
                            "Unable to verify the API key."
                        )

                except Exception:

                    st.error(
                        "The API key could not be verified. "
                        "Check the key and try again."
                    )


# ============================================================
# ACTIVE ASSISTANT SECTION
# ============================================================

else:

    st.markdown(
        '<div class="info-card"><div class="info-title">How can I help you?</div><div class="info-text">Ask questions about washing modes, fabric care, cycle features, washing settings, and usage information.</div></div>',
        unsafe_allow_html=True
    )


    # ========================================================
    # DISPLAY CHAT HISTORY
    # ========================================================

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):
            st.markdown(
                message["content"]
            )


    # ========================================================
    # QUESTION INPUT
    # ========================================================

    typed_question = st.chat_input(
        "Ask your question..."
    )


    # ========================================================
    # SUGGESTED QUESTIONS
    # ========================================================

    st.markdown(
        '<div class="suggestion-title">Suggested Questions</div>',
        unsafe_allow_html=True
    )

    suggestions = [
        "What does the Cotton cycle do?",
        "Which cycle should I use for wool?",
        "What is the Bedding cycle?",
        "When should I use the Delicates cycle?"
    ]

    suggestion_col1, suggestion_col2 = st.columns(2)

    with suggestion_col1:

        if st.button(
            suggestions[0],
            key="suggestion_1",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                suggestions[0]
            )

        if st.button(
            suggestions[2],
            key="suggestion_3",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                suggestions[2]
            )

    with suggestion_col2:

        if st.button(
            suggestions[1],
            key="suggestion_2",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                suggestions[1]
            )

        if st.button(
            suggestions[3],
            key="suggestion_4",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                suggestions[3]
            )


    # ========================================================
    # SELECT QUESTION
    # ========================================================

    question = None

    if typed_question:

        question = typed_question.strip()

    elif st.session_state.pending_question:

        question = (
            st.session_state.pending_question
        )

        st.session_state.pending_question = None


    # ========================================================
    # PROCESS QUESTION
    # ========================================================

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching for the best answer..."
            ):

                try:

                    answer = generate_answer(
                        question,
                        st.session_state.api_key
                    )

                except Exception:

                    answer = (
                        "Unable to process your request. "
                        "Please try again."
                    )

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    '<div class="footer">Samsung Washing Machine Assistant</div>',
    unsafe_allow_html=True
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from knowledge_base import knowledge_base

# Get questions and answers
questions = list(knowledge_base.keys())
answers = list(knowledge_base.values())

# Convert questions into numerical vectors
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# Function to find the best answer
def get_answer(user_question):

    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(
        user_vector,
        question_vectors
    )

    best_match = similarity.argmax()
    score = similarity[0][best_match]

    if score < 0.15:
        return "Sorry, I don't know the answer. Please ask a Python-related question."

    return answers[best_match]
import streamlit as st

st.set_page_config(
    page_title="Personal Python Chatbot",
    page_icon="🐍"
)

st.title("🐍 Personal Python Chatbot")
st.success(
    "Hello! Welcome to Personal Python Chatbot. "
    "I am here to help you learn Python."
)

st.caption(
    "Ask questions about Python basics, loops, "
    "functions, lists, strings and OOP."
)
# Custom CSS Styling

st.markdown("""
<style>

.stApp {
    background-color: #F4F6FA;
}

h1 {
    color: #263B65;
    text-align: center;
    font-weight: bold;
}

.stChatMessage {
    border-radius: 12px;
    padding: 12px;
}

section[data-testid="stSidebar"] {
    background-color: #E8EDF7;
}

</style>
""", unsafe_allow_html=True)

st.write("Ask me anything about Python programming!")
# Sidebar
st.sidebar.title("About Chatbot")

st.sidebar.write(
    "This chatbot answers questions "
    "related to Python programming."
)

st.sidebar.subheader("Available Topics")

topics = [
    "Python Basics",
    "Variables",
    "Lists and Tuples",
    "Loops",
    "Functions",
    "OOP",
    "Dictionaries",
    "Strings"
]

for topic in topics:
    st.sidebar.write("•", topic)

st.sidebar.info("Personal Python Q&A Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []
    # Clear Chat Button
if st.sidebar.button("Clear Chat 🗑️"):
    st.session_state.messages = []
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_question = st.chat_input("Ask your Python question...")
# Sample Questions
st.sidebar.subheader("Sample Questions")

sample_question = st.sidebar.selectbox(
    "Choose a question",
    [
        "Select a question",
        "What is Python?",
        "What is a variable?",
        "What is a list?",
        "What is a loop?",
        "What is a function?",
        "What is OOP?"
    ]
)

if st.sidebar.button("Ask Sample Question"):
    if sample_question != "Select a question":
        user_question = sample_question

if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    response = get_answer(user_question)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

st.set_page_config(page_title="Resume Chatbot", page_icon="💼")
st.title("Chat with my Resume")
st.caption("Ask me anything about my skills, experience, or background.")

@st.cache_resource
def load_resources():
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(
        "resume_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    return vectorstore, llm

vectorstore, llm = load_resources()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me anything about this resume."}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("e.g. What are your skills?"):
    st.chat_message("user").write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.spinner("Thinking..."):
        docs = vectorstore.similarity_search(prompt, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])

        history = ""
        for msg in st.session_state.messages[-6:]:
            history += f"{msg['role']}: {msg['content']}\n"

        full_prompt = f"""You are a helpful assistant answering questions about a candidate based on their resume.
Use only the resume context below to answer. If the answer is not in the context, say you don't know.

Resume context:
{context}

Conversation so far:
{history}

Answer the latest question: {prompt}"""

        response = llm.invoke(full_prompt)
        answer = response.content

    st.chat_message("assistant").write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
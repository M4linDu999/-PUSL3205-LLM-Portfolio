import os
import streamlit as st
from langchain_ollama import ChatOllama
from ingest import get_db, ingest_pdf

st.title("🎓 University AI Assistant")
st.caption("Ask questions based on university documents")

db = get_db()
llm = ChatOllama(model="llama3.2:3b", temperature=0)

# Upload PDFs
with st.sidebar:
    st.header("Upload PDFs")
    files = st.file_uploader("Choose PDFs", type="pdf", accept_multiple_files=True)
    if files and st.button("Add to knowledge base"):
        os.makedirs("data", exist_ok=True)
        for f in files:
            path = os.path.join("data", f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            n = ingest_pdf(path, db)
            st.success(f"{f.name}: {n} chunks added")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# Chat input
if q := st.chat_input("Ask your university question..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    results = db.similarity_search(q, k=4)
    context = "\n\n".join(r.page_content for r in results)
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {q}"""

    with st.chat_message("assistant"):
        answer = llm.invoke(prompt).content
        st.markdown(answer)
        with st.expander("Sources"):
            for r in results:
                st.write(f"{os.path.basename(r.metadata.get('source', ''))} - page {r.metadata.get('page', 0) + 1}")
    st.session_state.messages.append({"role": "assistant", "content": answer})
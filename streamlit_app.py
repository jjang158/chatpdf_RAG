import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

import os
import tempfile

# OpenAI API 키 입력
openai_api_key = st.sidebar.text_input("🔑 OpenAI API Key", type="password")

st.title("LLM 문서 기반 QA 앱")
st.write("PDF 파일을 업로드하고, 내용을 기반으로 질문해보세요.")

# 파일 업로드
uploaded_file = st.file_uploader("PDF 파일 업로드", type="pdf")

if uploaded_file and openai_api_key:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # 1. 문서 로드 및 분할
    loader = PyPDFLoader(tmp_path)
    docs = loader.load()

    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # 2. 벡터스토어 생성
    embeddings = OpenAIEmbeddings(api_key=openai_api_key)
    vectorstore = Chroma.from_documents(chunks, embedding=embeddings)

    # 3. LLM 및 QA 체인 구성
    llm = ChatOpenAI(model="gpt-3.5-turbo", api_key=openai_api_key)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )

    # 4. 질문 입력
    question = st.text_input("💬 질문을 입력하세요:")

    if question:
        with st.spinner("답변 생성 중..."):
            result = qa_chain.run(question)
            st.markdown(f"### 🤖 답변:\n{result}")

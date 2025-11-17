# --- الكود الجديد (استبدل الملف app.py بالكامل بهذا) ---
import streamlit as st
import os
import time
import shutil

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
# ❌ إزالة هذا السطر المسبب للمشكلة:
# from langchain.chains.combine_documents import create_stuff_documents_chain 

# ✅ الاستيراد الجديد لمكونات LCEL الأساسية:
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser # لإخراج النص
from operator import itemgetter 

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv
load_dotenv()

# --- 1. إعدادات الـ API والموديل ---
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error("GROQ_API_KEY is not set in environment variables.")
    st.stop()
llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.1-8b-instant")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- دالة مساعدة لتنسيق المستندات (مطلوبة لـ LCEL) ---
def format_docs_for_stuffing(docs):
    """
    تقوم بدمج محتوى المستندات المسترجعة في سلسلة نصية واحدة.
    """
    return "\n\n".join(doc.page_content for doc in docs)

# 💡 ملاحظة: الآن نستخدم {context} كنص تم تنسيقه وليس قائمة مستندات

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the questions based on the provided context only. Provide the most accurate response and mention the source document if possible. If the answer is not in the context, state that you cannot find the information.\nContext: {context}"),
    ("human", "Question: {input}")
])
# --- دالة مساعدة لتنسيق المستندات (مطلوبة لـ LCEL) ---
def format_docs_for_stuffing(docs):
    """
    تقوم بدمج محتوى المستندات المسترجعة في سلسلة نصية واحدة.
    """
    return "\n\n".join(doc.page_content for doc in docs)

# --- 2. دالة بناء المتجهات (Vector Embedding) ---
def create_vector_embedding(file_source, uploaded_files=None):
    st.session_state.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    all_documents = []
    temp_dir = "temp_uploaded_pdfs"

    try:
        if file_source == "Upload Files":
            if not uploaded_files:
                st.warning("Please upload PDF files to proceed.")
                return False
                
            os.makedirs(temp_dir, exist_ok=True)
            
            for uploaded_file in uploaded_files:
                if uploaded_file.type != "application/pdf":
                    st.warning(f"Skipping file: {uploaded_file.name} - only PDF files are supported.")
                    continue
                    
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                loader = PyPDFLoader(temp_path)
                all_documents.extend(loader.load())
            
            if os.path.isdir(temp_dir):
                shutil.rmtree(temp_dir) 

        elif file_source == "Fixed Directory":
            DATA_DIR = "research_papers" 
            if not os.path.isdir(DATA_DIR) or not os.listdir(DATA_DIR):
                st.error(f"Error: The fixed directory '{DATA_DIR}' is not found or is empty.")
                return False
                
            loader = PyPDFDirectoryLoader(DATA_DIR)
            all_documents = loader.load()
        
        if not all_documents:
            st.warning("No valid PDF documents were loaded.")
            return False
            
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        final_documents = text_splitter.split_documents(all_documents[:50]) 

        st.session_state.vectors = FAISS.from_documents(final_documents, st.session_state.embeddings)
        st.session_state.rag_ready = True
        return True

    except Exception as e:
        st.error(f"An error occurred during document processing: {e}")
        if os.path.isdir(temp_dir):
            shutil.rmtree(temp_dir)
        return False

# --- 3. واجهة Streamlit (UI) ---

st.title("🤖 RAG Document Q&A With Groq And Llama3")
st.subheader("إجابات سريعة من مستنداتك البحثية")
st.markdown("---")

# ... (واجهة المستخدم للـ Radio Button وزر Build Database لم تتغير) ...
data_source = st.radio(
    "**Choose your data source:**",
    ("Fixed Directory", "Upload Files"),
    key="data_source",
    horizontal=True
)

uploaded_files = None
if data_source == "Upload Files":
    uploaded_files = st.file_uploader("**Upload your PDF files here**", type="pdf", accept_multiple_files=True)

if st.button("🚀 Build Vector Database", type="primary"):
    if "vectors" in st.session_state:
        del st.session_state.vectors
        st.session_state.rag_ready = False
        
    with st.spinner(f'Building Vector Database from **{data_source}**...'):
        is_successful = create_vector_embedding(data_source, uploaded_files)
        
    if is_successful:
        st.success("✅ Vector Database is ready! You can now ask questions.")
    else:
        st.warning("⚠️ Database was not built. Please check for errors or upload files.")

st.markdown("---")
# --- 4. معالجة سؤال المستخدم (التعديل الرئيسي هنا) ---
if "rag_ready" in st.session_state and st.session_state.rag_ready:
    user_prompt = st.chat_input("اسأل سؤالك حول المستندات البحثية هنا...")
    
    if user_prompt:
        try:
            retriever = st.session_state.vectors.as_retriever()
            
            # 2. بناء سلسلة RAG باستخدام LCEL بالكامل (بدون create_stuff_documents_chain)
            rag_chain = (
                {
                    # 1. الاسترداد والتنسيق (يتم تخزين الناتج في مفتاح 'context')
                    "context": itemgetter("input") | retriever | format_docs_for_stuffing,
                    # 2. تمرير السؤال الأصلي (user_prompt)
                    "input": RunnablePassthrough(),
                }
                # 3. إدخال المفاتيح (context و input) في الـ prompt ثم LLM
                | prompt
                | llm
                | StrOutputParser() # لضمان إخراج الإجابة كنص
            )

            # معالجة الاستجابة
            start = time.process_time()
            
            # 3. استدعاء السلسلة والحصول على الإجابة
            response_answer = rag_chain.invoke({'input': user_prompt})
            
            # 4. استرجاع المستندات للعرض في Expander (لا يزال مطلوبًا بشكل منفصل)
            retrieved_docs = retriever.invoke(user_prompt) 

            response_time = time.process_time() - start

            # 5. عرض الإجابة
            with st.chat_message("user"):
                st.write(user_prompt)
            
            with st.chat_message("assistant"):
                # الآن الإجابة موجودة مباشرة في response_answer
                st.write(response_answer) 
                st.info(f"**⏰ Response Time (Groq):** {response_time:.2f} seconds")
            
                ## عرض سياق المستندات (Context)
                with st.expander("🔗 Document Source (Context)"):
                    for i, doc in enumerate(retrieved_docs): 
                        st.markdown(f"**Chunk {i+1}**")
                        st.code(doc.page_content, language="markdown")
                        if doc.metadata.get('source'):
                            st.caption(f"Source File: **{os.path.basename(doc.metadata['source'])}**")
                        st.markdown('---')

        except Exception as e:
            st.error(f"❌ An error occurred during RAG query: {e}")
            
else:
    st.info("ℹ️ Please select a data source and click **'Build Vector Database'** to start asking questions.")
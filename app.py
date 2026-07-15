import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

# LangChain Imports
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader, PyPDFLoader # Added PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# ==========================================
# 1. UI AESTHETICS & STRUCTURE
# ==========================================
st.set_page_config(page_title="RAG Workspace", page_icon="✨", layout="wide")

# Custom CSS for a clean, modern, and structural look
st.markdown("""
<style>
    /* Clean up the main container padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    /* Structural styling for the file uploader */
    [data-testid="stFileUploadDropzone"] {
        border: 1px dashed #7b7b7b;
        border-radius: 8px;
        background-color: transparent;
    }
    /* Minimalist headers */
    h1, h2, h3 {
        font-weight: 500 !important;
        letter-spacing: -0.5px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. MODEL INITIALIZATION
# ==========================================
@st.cache_resource
def get_models():
    """Initialize models once to avoid reloading on every UI interaction."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    return llm, embedding_model

llm, embedding_model = get_models()

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# 3. SIDEBAR: DOCUMENT UPLOAD & PROCESSING
# ==========================================
with st.sidebar:
    st.title("Knowledge Base")
    st.caption("Upload your structural text data here to build the context.")
    
    # Updated to accept PDF files as well
    uploaded_file = st.file_uploader("Upload a document", type=["txt", "pdf"])
    
    if uploaded_file and st.button("Process Document", type="primary", use_container_width=True):
        with st.spinner("Processing and building vector database..."):
            # Determine file extension to save it correctly
            file_extension = os.path.splitext(uploaded_file.name)[1].lower()
            
            # Save uploaded file to a temporary location with the correct extension
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:
                # Document Loading dynamically based on extension
                if file_extension == ".pdf":
                    loader = PyPDFLoader(tmp_path)
                else:
                    loader = TextLoader(tmp_path)
                
                docs = loader.load()

                # Chunking
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=512,           
                    chunk_overlap=50,        
                    length_function=llm.get_num_tokens, 
                    separators=["\n\n", "\n", " ", ""] 
                )
                chunks = splitter.split_documents(docs)

                # Vector Store Creation
                vectorstore = Chroma(
                    embedding_function=embedding_model,
                    persist_directory="./chroma-db"
                )
                for doc in chunks:
                    vectorstore.add_documents([doc])
                    print(f"Added: {doc.metadata['source']}")
                
                st.success(f"Successfully processed {len(chunks)} text chunks!")
            except Exception as e:
                st.error(f"An error occurred: {e}")
            finally:
                os.remove(tmp_path) # Clean up the temp file

# ==========================================
# 4. MAIN LAYOUT: CHAT INTERFACE
# ==========================================
st.title("✨ Workspace Assistant")
st.caption("Ask questions based on your uploaded documents. The AI will strictly use the provided context.")

# Display existing chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message to chat state and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            # Load Vectorstore
            vectorstore = Chroma(
                persist_directory="./chroma-db",
                embedding_function=embedding_model
            )
            retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
            )

            # Retrieve Docs
            docs = retriever.invoke(prompt)
            context = "\n\n".join([doc.page_content for doc in docs])

            # Generate Prompt
            template = ChatPromptTemplate.from_messages([
                ("system", "Use ONLY the context provided by the user. If the answer is not available - return Sorry, I could not find this."),
                ("human", "Context:\n{context}\n\nQuestion: {question}")
            ])
            
            final_prompt = template.invoke({
                "context": context,
                "question": prompt
            })

            # Stream the response back to the UI
            response = llm.invoke(final_prompt)
            st.markdown(response.content)
            
    # Add assistant response to chat state
    st.session_state.messages.append({"role": "assistant", "content": response.content})
from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
splitter=RecursiveCharacterTextSplitter(chunk_size=150,chunk_overlap=20)


def pdf_reader(file_path: str):
    try:
             loader=PyPDFLoader(file_path)
             document=loader.load()
     
             chunks=splitter.split_documents(document)
     
             vectordb=FAISS.from_documents(chunks,embeddings)
             return vectordb
    except:
        print("Error loading file")



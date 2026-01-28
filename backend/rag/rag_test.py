from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.tools import DuckDuckGoSearchRun


llm = OllamaLLM(model="gemma:2b",temperature=0.2)

def pdfHandler(fileName: str):
    try:
        with open(fileName, "r", encoding="utf-8") as f:
          return f.read()
    except:
        print("Error Occurred")

text = pdfHandler('./file.txt')

def textSplitter():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    return splitter.split_documents([Document(page_content=text)])
    

doc = textSplitter()

def createEmbeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-miniLM-L6-v2")


embeddings = createEmbeddings()

vectordb = FAISS.from_documents(doc,embeddings)

question = "Why do objects fall down?"

retrieved_result = vectordb.similarity_search(question,k=2)

content = "\n".join([chunk.page_content for chunk in retrieved_result])


prompt = f"""You are a helpful assistant. 

1. First, check if the "Context" below contains the answer to the question.
2. If the Context has the answer, use it.
3. If the Context does NOT have the answer, answer the question using your own general knowledge. 

Context:
{content}

Question:
{question}

Answer:"""

#print(content)
#print(text[100])

print(llm.invoke(prompt))
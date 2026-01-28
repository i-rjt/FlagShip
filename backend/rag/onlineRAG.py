from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.documents import Document
from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter #Convert data into chunks
from langchain_huggingface import HuggingFaceEmbeddings  #Mathematical conversion of similarity
from langchain_community.vectorstores import FAISS  #DB 
#from pdf_rag import pdf_reader

llm = OllamaLLM(model="gemma:2b",temperature=0.8) #model

searchEngine = DuckDuckGoSearchRun() #Online search if data not find in llm

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def webSearchAgent(question):
    results=searchEngine.run(question)
    clean_result = " ".join(results.split())
    splitter=RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=20)
    document=[Document(page_content=clean_result)]
    splitted_text=splitter.split_documents(document)
    vectordb=FAISS.from_documents(splitted_text,embeddings)

    retrieved_result=vectordb.similarity_search(question,k=10)

    context = "\n".join([chunk.page_content for chunk in retrieved_result])
    #context = "The center mass gravity of the moon is 1.62 m/s2 even when power is low."
    prompt = {
                 "Simple Explanation": f"""
         Explain the topic in very simple words.
         Use examples.
         
         Context:
         {context}
         
         Question:
         {question}
         """,
                 "Detailed Explanation": f"""
         Explain the topic in detail with proper reasoning.
         
         Context:
         {context}
         
         Question:
         {question}
         """,
                 "Exam Ready Answer": f"""
         Answer the question in an exam-ready format
         with key points and short paragraphs.
         
         Context:
         {context}
         
         Question:
         {question}
         """
    }

    #print(context)

    answers = {}
    for title,ans in prompt.items():
        answers[title] = llm.invoke(ans)
    return answers,context
    
#file_path="./data/systemdesign.pdf"
#pdf_vector_database =  pdf_reader(file_path)

#def pdf_agent():
#        document = pdf_vector_database.similarity_search(question,k=10)#

#        if document: 
#                context = "\n".join([doc.text_content for doc in document])#

#                prompt = {
#                        "Simple Explanation": f"""
#                 Explain the topic in very simple words.
#                 Use examples.#

#                 Context:
#                 {context}#

#                 Question:
#                 {question}
#                 """,
#                         "Detailed Explanation": f"""
#                 Explain the topic in detail with proper reasoning.#

#                 Context:
#                 {context}#

#                 Question:
#                 {question}
#                 """,
#                         "Exam Ready Answer": f"""
#                 Answer the question in an exam-ready format
#                 with key points and short paragraphs.#

#                 Context:
#                 {context}#

#                 Question:
#                 {question}
#                 """ }#

#                answer = llm.invoke(prompt)
#                return answer 

       # return webSearchAgent(question)

#result=webSearchAgent("Who is superman ?")

#print(result)


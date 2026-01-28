from langchain_ollama import OllamaLLM 

llm = OllamaLLM(
    model="gemma:2b",
    temperature=0.5
)


def ask_model(prompt: str):
    return llm.invoke(prompt)


result=ask_model("Explain who is saitama" + "in simple terms")
print(result)




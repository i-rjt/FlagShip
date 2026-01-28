from langchain_ollama import OllamaLLM
llmModel = OllamaLLM(model="gemma:2b",temperature=0.3) 


def quiz_generate(question,context):

    prompt=f"""
        create a quiz based only on the data and context below and the given question. Return only json format.

        {question}

        Context:
        {context}

        Rules:
            - Create 5 multiple-choice questions
            - 4 Options each (A,B,C,D)
            - clearly mark the correct answer
            - only JSON like format without curly braces
        """
    return llmModel.invoke(prompt) #Start the model and return the value to calling fn


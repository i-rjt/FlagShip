import streamlit 
from backend.rag.onlineRAG import webSearchAgent
from backend.llm.quiz import quiz_generate


def background_image():
    streamlit.markdown(
        """
        <style>
        .stApp {
            background-image: url("https://res.cloudinary.com/dcufjtkvl/image/upload/v1769578922/image2_ecf4kf.jpg");
            background-attachment: fixed;
            background-size: cover;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

background_image()


streamlit.title("AI Study Buddy")

question = streamlit.text_input("Ask a question")

if streamlit.button("Get Answer"):
    answers,context=webSearchAgent(question)
    streamlit.session_state.last_context = context
    for title,ans in answers.items():
        with streamlit.expander(title):         #expand the details of answer        
         streamlit.write("Answer: ")
         streamlit.write(ans)



if streamlit.button("Create Quiz"):
    if streamlit.session_state.last_context:
        context = streamlit.session_state.last_context

        quiz=quiz_generate(question,context)

        streamlit.write("Quiz: ")
        streamlit.write(quiz)
    else:
        streamlit.write("Ask a question first to generate quiz")


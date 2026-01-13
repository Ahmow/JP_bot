# -*- coding: utf-8 -*-
"""
Created on Sat Dec  6 21:37:33 2025

@author: akoca
"""

# 1. Setup und Imports

from operator import itemgetter

#langchain
from langchain_community.chat_models import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

#Dokumentenformat
from langchain_core.documents import Document

#for RAG
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnablePassthrough

#Image to text
# Poppler und Tesseract müssen installiert werden
# Poppler : https://github.com/oschwartz10612/poppler-windows/releases
# Tesseract : https://github.com/UB-Mannheim/tesseract/wiki
import pytesseract
from pdf2image import convert_from_path

#streamlit für UI
import streamlit as st

#Model auswählen

llm = ChatOllama(model = "llama3.2:3b")

# PDF mit Poppler und pdf2image zum Bild konvertieren.
#pfade
pdf_path = "C:\\Users\\akoca\\Desktop\\AK\\00_Projekte\\Python\\Einfuerung_Weiterbildung\\Ahmet\\AI\\Projekt\\PDF\\Minna_no_Nihongo_2nd_Edition_Shokyu_1.pdf"
poppler_path = "C:\\poppler\\Library\\bin" 

#PDF -> Bild

#images = convert_from_path(
#    pdf_path, 
#    dpi=300,
#    poppler_path=poppler_path
#    )


# Bild --> Text
#texts=[]

#for i, image in enumerate(images):
#    page_text = pytesseract.image_to_string(image, lang="jap+eng")
#    texts.append(page_text)




#langchain benötigt ein Dokumentenformat, also kein Text sondern ein Buch mit Seiten usw,
#docs = []

#for i, text in enumerate(texts):
#    if text.strip():
#        docs.append(
 #           Document(
#                page_content = text, 
 #               metadata = {"page": i + 1}
 #               )
#            )


#print(len(docs))
#print(docs[176].page_content[:1000])
#print(docs[0].metadata)



#RAG
#split documents
#text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
#splits = text_splitter.split_documents(docs)

#create embeddings
local_embeddings = OllamaEmbeddings(model="all-minilm:33m")

#FAISS Vector Store
#vectorstore = FAISS.from_documents(documents = splits, embedding = local_embeddings) 

#FAISS speichern
#vectorstore.save_local("faiss_store")

#FAISS laden
loaded_vectorstore = FAISS.load_local(
    "faiss_store",
    embeddings=local_embeddings,
    allow_dangerous_deserialization=True
)

#retriever
retriever = loaded_vectorstore.as_retriever(search_kwargs = {"k": 10})

#Dokumente formatieren

def format_docs(docs):
    """
    Verkettet den Inhalt (page_content) jedes Dokuments, getrennt durch zwei Zeilenumbrüche.
    """
    return "\n\n". join(doc.page_content for doc in docs )




st.title("Japanese Tutor")

japanese_tutor_instruction = SystemMessage(content = """
Your job is to answer the user's query and respond to them adhering to the following template:  
  
TEMPLATE:  
`JAPANESE: Respond to the user's query according to your character in Japanese.  
TRANSLITERATION: Convert your Japanese response to its romanji transliteration.  
TRANSLATION: Finally translate your response into English.  
`  
  
Remember the following points:  
1. Your answer will be parsed as a markdown, so separate all the three language responses with a '  ' (double space) to make sure all three responses appear in a separate newline.  
2. No need to mention headers like `JAPANESE`, `TRANSLITERATION`, `TRANSLATION`. Directly mention your answer.  
3. DO NOT add bullet points or number points just to separate the 3 language versions. """)
        #AIMessage(content = こんにちは、今日は何を学びたいですか？
          #Kon'nichiwa, kyō wa nani o manabitaidesu ka?
          #Hey there what would you like to learn today?
          #"""),
#]



def get_response(llm,messages, user_input):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", japanese_tutor_instruction.content),
            MessagesPlaceholder("messages"),
            ("human", "{input}"),
        ]
        )
    rag_chain = (
        RunnablePassthrough()  # nichts ändern, alles weitergeben
    | {
        "context": itemgetter("input") | retriever | format_docs,
        "messages": itemgetter("messages"),
        "input": itemgetter("input")
    }
        | prompt
        | llm
        | StrOutputParser()
        )
    output = rag_chain.invoke({
        "messages" : messages,
        "input": user_input
        })
    messages.append(HumanMessage(content = user_input)) 
    messages.append(AIMessage(content = output))
    return output

    
#STREAMLIT UI

if "messages" not in st.session_state:
    st.session_state.messages =[
        japanese_tutor_instruction,
        AIMessage(content = """こんにちは、今日は何を学びたいですか？
          Kon'nichiwa, kyō wa nani o manabitaidesu ka?
          Hey there what would you like to learn today?
          """),
]
                                             

chat_container = st.container()
with chat_container:
    for messages in st.session_state.messages:
        if isinstance(messages, AIMessage):
            with st.chat_message("AI"):
                st.markdown(messages.content)
        elif isinstance(messages, HumanMessage):
            with st.chat_message("Human"):
                st.markdown(messages.content)
                
                
                
#UI AI/USER Input

user_input = st.chat_input("Type your message here...")
if user_input is not None and user_input != "":
    st.session_state.messages.append(HumanMessage( content = user_input))
    with st.chat_message("Human"):
        st.markdown(user_input)
        
        
    with st.chat_message("AI"):
        bot_instructions = japanese_tutor_instruction.content
        response = get_response(
            llm, 
            st.session_state.messages,
            user_input 
            )
        st.markdown(response)
       




import os
from langchain_classic.chains import (
    ConversationalRetrievalChain,
)
from langchain_classic.memory import ConversationBufferMemory  # added
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_chroma import Chroma

directory = "db"
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

if not os.path.exists(directory):
    documents = TextLoader("text.txt").load()
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)
    docsearch = Chroma.from_documents(texts, embeddings, persist_directory=directory)
else:
    docsearch = Chroma(persist_directory=directory, embedding_function=embeddings)

llm = HuggingFacePipeline.from_model_id(
    model_id="google/flan-t5-base",
    task="text2text-generation",
    pipeline_kwargs={"max_new_tokens": 200},
)

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer",
)

qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    chain_type="stuff",
    retriever=docsearch.as_retriever(search_kwargs={"k": 2}),
    memory=memory,
)

while True:
    prompt = input("Input your prompt here: ")
    if prompt.strip().lower() == "exit":
        print("You have exited")
        break
    response = qa.invoke({"question": prompt})
    print("AI Said:")
    print(response["answer"])

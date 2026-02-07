from langchain_community.document_loaders import WebBaseLoader,PyPDFLoader,PyMuPDFLoader
from langchain_community.document_loaders.text import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

loader=TextLoader('speech.txt')
docs=loader.load()
# print("Original Document:", docs[0].page_content)

text_splitters=RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=50)
split_docs=text_splitters.split_documents(docs)
print("Split Document 1:", split_docs[0].page_content)


embeddings=OpenAIEmbeddings(model="text-embedding-3-small" ,dimensions=1024)
# text = "LangChain is the framework for building context-aware reasoning applications"
response = embeddings.embed_query(split_docs[0].page_content)
print("Embedding Response:", response)
print(len(response))

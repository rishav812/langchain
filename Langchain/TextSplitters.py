from langchain_community.document_loaders import WebBaseLoader,PyPDFLoader,PyMuPDFLoader
from langchain_community.document_loaders.text import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# loader=PyMuPDFLoader('syllabus.pdf')
# docs=loader.load()

# text_spliiter=RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=50)
# split_docs=text_spliiter.split_documents(docs)
# print("split_docs[0]:")
# print(split_docs[0])
# print("split_docs[1]:")
# print(split_docs[1])

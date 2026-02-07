from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os
from pinecone import ServerlessSpec
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["PINECONE_API_KEY"]=os.getenv("PINECONE_API_KEY")
# print("pinecone", os.environ["PINECONE_API_KEY"])


class DataIngestion:
    def docLoader():
        try:
            loader = PyMuPDFLoader("syllabus.pdf")
            docs = loader.load()
            return docs
        except Exception as e:
            return []

    def semanticChunking(docs):
        try:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=200,
                chunk_overlap=100,
                # separators=["\n\n", "\n", ".", " "]
            )
            split_docs = text_splitter.split_documents(docs)
            print("split_docs",len(split_docs))
            return split_docs
        except Exception as e:
            return []
    
    def embeddingChunk():
        try:
            embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small",
                dimensions=1024
            )

            # texts = [doc.page_content for doc in split_docs]
            # response = embeddings.embed_documents(texts)
            return embeddings

        except Exception as e:
            print("Embedding error:", e)
            return []
    

    def createVectorStore(split_docs, embeddings):
        index_name = "langchain-test-index"

        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

        if not pc.has_index(index_name):
            pc.create_index(
                name=index_name,
                dimension=1024,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )

        index = pc.Index(index_name)

        vector_store = PineconeVectorStore(
            index=index,
            embedding=embeddings
        )
        vector_store.add_documents(split_docs)

        return vector_store


docs = DataIngestion.docLoader()

if docs:
    split_text = DataIngestion.semanticChunking(docs)
    print("Total chunks:", len(split_text))

    embedding = DataIngestion.embeddingChunk()
    # print("Total embeddings:", len(embedding))

    vector_store = DataIngestion.createVectorStore(split_text, embedding)
    print("Vector Store:", vector_store)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import faiss
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore

load_dotenv()
os.environ["GEMINI_API_KEY"] = os.getenv("GEMINI_API_KEY")

# embedding = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001')
embedding = OpenAIEmbeddings(model="text-embedding-3-small" ,dimensions=1024)
# result = embedding.embed_query("Delhi is the Capital of India")
# print(result)

# ---------------cosinesimilarity-------------
# document=["Who is the President of USA?",
#           "wHO IS THE President of China?",
#           "Who is the Prime Minister of India?"]

# query="Narendra Modi is the Prime Minister of India"

# embedding = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001', dimensions=1024)
# doc_embeddings = embedding.embed_documents(document)
# query_embedding = embedding.embed_query(query)
# # similarity_scores=cosine_similarity([query_embedding], doc_embeddings)
# print("Similarity Scores:", similarity_scores)

# ---------------Euclidean Distance-------------
# doc_embeddings = embedding.embed_documents(document)
# query_embedding = embedding.embed_query(query)
# similarity_scores=euclidean_distances([query_embedding], doc_embeddings)
# print("Euclidean Distance Scores:", similarity_scores)

# ---------------vector-store----------------

index = faiss.IndexFlatL2(1024) 

vector_store=FAISS(
    embedding_function=embedding,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={},
)


# vector_store.add_texts(["AI is future", "AI is powerful","Dogs are cute"])

# print(vector_store.index_to_docstore_id)
print(vector_store.similarity_search("AI",k=2))
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import faiss
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.docstore.in_memory import InMemoryDocstore
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv
import os   

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
model = ChatOpenAI(model="gpt-4", temperature=0)


loader=PyPDFLoader('syllabus.pdf')
docs=loader.load()
# print(docs)

text= RecursiveCharacterTextSplitter(chunk_size=200,chunk_overlap=50)
split_docs=text.split_documents(docs)
print(len(split_docs))

# embedding = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001')

index = faiss.IndexFlatL2(384)
vector_store=FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={}
)
print("Adding documents to vector store...",vector_store)
vector_store.add_documents(split_docs)

# query = "What is this document about?"
# results = vector_store.similarity_search(query, k=3)
# print("Results>>",results)
# print(f"\nTop 3 relevant chunks for: '{query}'")
# for i, doc in enumerate(results, 1):
#     print(f"\n{i}. {doc.page_content[:100]}...")

retriever=vector_store.as_retriever(search_kwargs={"k":3})
print("Retriever>>",retriever)


prompt = ChatPromptTemplate.from_template("""
            Answer the question based only on the following context:

            {context}

            Question: {question}

            Answer:
        """)

def format_docs(docs):
    print("docs>>",docs)
    formatted = "\n\n".join([doc.page_content for doc in docs])
    print("formated>>",formatted)
    return formatted

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)
question = "What is this document about?"
answer = rag_chain.invoke(question)
print(f"\nQuestion: {question}")
print(f"Answer: {answer}")
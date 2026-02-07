from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pinecone import ServerlessSpec
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from rag_pdf_loader import DataIngestion
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

embeddings = DataIngestion.embeddingChunk()

load_dotenv()
os.environ["PINECONE_API_KEY"]=os.getenv("PINECONE_API_KEY")

index_name = "langchain-test-index"

pc=Pinecone(api_key=os.environ["PINECONE_API_KEY"])

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=1024,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index= pc.Index(index_name)

vector_store=PineconeVectorStore(
    index=index,
    embedding=embeddings
)

retriever=vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.7} #hyperparameter
)

prompt=PromptTemplate(
    template="""You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.\nQuestion: {question} \nContext: {context} \nAnswer:""",
    input_variables=['context', 'question']
)

def format_docs(docs):
    format_response = "\n\n".join(doc.page_content for doc in docs)
    print("format_response>>>>>",format_response)
    return format_response


model = ChatOpenAI(
    model="gpt-4", 
    temperature=0
)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

response = rag_chain.invoke("what is llama model?")
print("response>>", response)

# response = model.invoke('What is the capital of India')
# print("response>>>",response)
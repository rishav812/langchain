from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

def create_vector_store():
    
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en")
    
    loader = DirectoryLoader("./data2", glob="./*.txt", loader_cls=TextLoader)
    docs = loader.load()
    print(f"Loaded {len(docs)} documents")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50
    )
    
    new_docs = text_splitter.split_documents(documents=docs)
    print(f"Split into {len(new_docs)} chunks")
    
    # Persist to disk
    db = Chroma.from_documents(
        new_docs, 
        embeddings, 
        persist_directory="./chroma_db"
    )
    
    print("Vector store created and saved to ./chroma_db")
    return db

if __name__ == "__main__":
    create_vector_store()
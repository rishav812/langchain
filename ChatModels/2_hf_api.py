from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()

print("Token present:", bool(os.getenv("HUGGINGFACEHUB_API_TOKEN")))
print("Token value (first 8 chars):", (os.getenv("HUGGINGFACEHUB_API_TOKEN") or "")[:8])

token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not token:
    raise ValueError("HUGGINGFACEHUB_API_TOKEN not found in environment variables. Please check your .env file.")

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
    task="chat-completion",
    # client=client
)

model= ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of India")
print(result.content)
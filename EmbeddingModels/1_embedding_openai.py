from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(
    model='text-embedding-3-large',
    # model_kwargs={"dimension": 32}  # ✅ correct way to specify dimension
)

result = embedding.embed_query("Delhi is the Capital of India")

print(str(result))
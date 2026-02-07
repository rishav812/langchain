import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate,PromptTemplate
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser,PydanticOutputParser
from pydantic import BaseModel,Field

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")
os.environ["LANGCHAIN_TRACING_V2"] = "true"

# -------------------model--------------------------------
# llm = ChatOpenAI(model_name="gpt-4")
# result=llm.invoke("Who is Prime Minister of India?")
# print(result.content)


# ----------------------------------------------------
model=ChatGroq(model_name="qwen/qwen3-32b")
response=model.invoke("Who is Prime Minister of India?")
print(response.content)

    
# --------------------chaining--------------------------------
# model=ChatGroq(model_name="qwen/qwen3-32b")
# prompt= ChatPromptTemplate.from_messages(
#     [
#         ("system","You are an expert AI Engineer.Provide an answer based on the question"),
#         ("user","{input}")
#     ]
# )
# chain=prompt|model
# response=chain.invoke({"input":"What is RAG?"})
# print(response.content)


# --------------------outputparser-----------------------------
# output_parser=StrOutputParser()
# prompt= ChatPromptTemplate.from_messages(
#     [
#         ("system","You are an expert AI Engineer.Provide an answer based on the question"),
#         ("user","{input}")
#     ]
# )
# model=ChatGroq(model_name="qwen/qwen3-32b")
# chain=prompt|model|output_parser
# response=chain.invoke({"input":"What is RAG?"})
# print(response)


# ------------------json outputparser---------------------------
# jsonOutputParser=JsonOutputParser()             
# prompt= PromptTemplate(
#     template="Answer the user query \n {format_instructions}\n User Query: {query}",
#     input_variables=["query"],
#     partial_variables={"format_instructions":jsonOutputParser.get_format_instructions()}
# )

# model=ChatGroq(model_name="qwen/qwen3-32b")

# chain=prompt|model|jsonOutputParser
# response=chain.invoke({"query":"Give me the details of 2 programming languages in json format with name,year of creation and creator"})
# print(response)


# ------------------pydantic outputparser---------------------------
class Product(BaseModel):
    name: str=Field(description="Name of the Product")
    details: str=Field(description="Details of the product")
    price: float|int= Field(description="Price of the product")

jsonOutputParser=JsonOutputParser(pydantic_object=Product)
prompt=ChatPromptTemplate.from_messages(
    [
        ("system","You are a world class chef. {format_instructions}"),
        ("user","Provide a recipe for {product_name}")
    ]
)

model=ChatGroq(model_name="qwen/qwen3-32b")

chain=prompt | model | jsonOutputParser
response=chain.invoke({"product_name":"Iphone16", "format_instructions":jsonOutputParser.get_format_instructions()})
print(response)
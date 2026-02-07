import operator
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph,END
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

parser = StrOutputParser()

# embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en")
# # print(len(embeddings.embed_query("hi")))

# loader=DirectoryLoader("./data2", glob="./*.txt",loader_cls=TextLoader)
# docs=loader.load()
# # print("print",docs)

# text_splitter=RecursiveCharacterTextSplitter(
#     chunk_size=200,
#     chunk_overlap=50
# )

# new_docs=text_splitter.split_documents(documents=docs)
# doc_string=[doc.page_content for doc in new_docs]
# print(doc_string)

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={"k": 3})


# ---------------------------------------------------------------

# Agentstate={}
# Agentstate["messages"]=[]
# Agentstate["messages"].append("hi how are you?")
# Agentstate["messages"].append("what are you doing?")
# print(Agentstate)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

model=ChatOpenAI(
    model="gpt-4",
    temperature=0
)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

workflow = StateGraph(AgentState)

def fun1(state:AgentState):
    question=state["messages"][-1]
    print("question>>>>",question)

    template="""
        Your task is to classify the given user query into one of the following categories: [USA,Not Related]. 
        Only respond with the category name and nothing else.

        User query: {question}
        """
    # print("form_inst>>>",parser.get_format_instructions())
    prompt= PromptTemplate(
        template=template,
        input_variables=["question"],
        # partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    chain = prompt | model | parser
    response = chain.invoke({"question":question}) 
    print("response-fun1>>>>>",response)
    return {"messages":[response]}

def router(state:AgentState):    
    last_message=state["messages"][-1]
    
    if "usa" in last_message.lower():
        return "RAG Call"
    else:
        return "LLM Call"

def fun2(state:AgentState):
    print("state-fun2",state)
    question = state["messages"][0]

    prompt=PromptTemplate(
        template="""You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.\nQuestion: {question} \nContext: {context} \nAnswer:""",
        input_variables=['context', 'question']
    )
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )
    result = rag_chain.invoke(question)
    return  {"messages": [result]}

def fun3(state:AgentState):
    print("-> LLM Call ->")
    question = state["messages"][0]
    
    complete_query = "Anwer the follow question with you knowledge of the real world. Following is the user question: " + question
    response = model.invoke(complete_query)
    return {"messages": [response.content]}


workflow.add_node("Supervisor",fun1)
workflow.add_node("RAG",fun2)
workflow.add_node("LLM",fun3)

workflow.set_entry_point("Supervisor")
workflow.add_conditional_edges(
    "Supervisor",
    router,
    {
      "RAG Call":"RAG",
      "LLM Call":"LLM"
    }
)


workflow.add_edge("RAG", END)
workflow.add_edge("LLM",END)

app=workflow.compile()
print(app.get_graph()) 
state={"messages":["what is a gdp of usa?"]}
print("final>>",app.invoke(state))
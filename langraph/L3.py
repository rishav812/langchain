from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import MessagesState
from langchain_core.tools import tool
from langgraph.graph import StateGraph,MessagesState,START,END

load_dotenv()

llm= ChatGroq(model_name="qwen/qwen3-32b")

# def call_model(state:MessagesState):
#     messages=state['messages']
#     response=llm.invoke(messages)
#     return {"messages":[response]}


# state= {"messages":["Hi, How are you"]}
# print(call_model(state))

# --------------------------normal workflow---------------------------------

# workflow=StateGraph(MessagesState)
# workflow.add_node("mybot",call_model)
# workflow.add_edge(START,"mybot")
# workflow.add_edge("mybot",END)
# app=workflow.compile()

# from IPython.display import Image, display
# display(Image(app.get_graph().draw_mermaid_png()))

# input={"messages":["hi hello how are you?"]}

# app.invoke(input)

# ----------------------------workflow with tool calling----------------------

@tool
def search(query:str):
    """this is my custom tool for searching a weather"""
    if "delhi" in query.lower():
        return "the temp is 45 degree and sunny"
    return "the temp is 25 degree and cloudy"

print(search.invoke("what is a temperature in delhi?"))


# --------------------bind tool calling with LLM----------------

tools=[search]

tool_with_llm=llm.bind_tools(tools)
response=tool_with_llm.invoke("what is a weather is delhi?")
print("response>>>",response)
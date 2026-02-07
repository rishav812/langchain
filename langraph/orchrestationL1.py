from langgraph.graph import StateGraph
from typing import TypedDict
# from IPython.display import Image,display

# class State(TypedDict):
#     text:str

# def function1(input1:State):
#     return {"text":input1["text"] + " from first function"}

# def function2(input2):
#     return {"text":input2["text"] + " Kumar from second function"}

# def function3(input3):
#     pass


# workflow1=StateGraph(State)

# workflow1.add_node("fun1",function1)
# workflow1.add_node("fun2",function2)

# workflow1.add_edge("fun1","fun2")

# workflow1.set_entry_point("fun1")

# workflow1.set_finish_point("fun2")

# app= workflow1.compile()
# print(app.get_graph()) 

# -----------mermaid graph----------------------------

# png_byte=app.get_graph().draw_mermaid_png()

# with open("graph.png","wb") as f:
#     f.write(png_byte)

# print("Graph saved as graph.png")

# result=app.invoke({"text":"Hi Rishav This side"})
# print(result)


# ------------streaming output---------------
# for output in app.stream({"text":"Hi Rishav This side"}):
#     print(output)
#     for key,value in output.items():
#         print(f"here is the output from {key}")
#         print("_______")
#         print(value)
#         print("\n")


# --------------llm tool call orchretration---------------

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

workforce2 = StateGraph(str)  

def llm(input1:str):
    model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')
    return model.invoke(input1).content

def count_token(input2:str):
    token = input2.split()
    token_number=len(token)
    return f"total token number in the generated answer is {token_number}"

workforce2.add_node("llm_tool_call",llm)
workforce2.add_node("count_llm_output_token",count_token)

workforce2.add_edge("llm_tool_call","count_llm_output_token")

workforce2.set_entry_point("llm_tool_call")
workforce2.set_finish_point("count_llm_output_token")

app = workforce2.compile()
# png_byte=app.get_graph().draw_mermaid_png()

# with open("graph.png","wb") as f:
#     f.write(png_byte)

# print("Graph saved as graph.png")

# result=app.invoke("can you tell me about the india's capital?")
# print(result)

for output in app.stream("can you tell me about the india's capital?"):
    for key,value in output.items():
        print(f"here is output from {key}")
        print("_______")
        print(value)
        print("\n")

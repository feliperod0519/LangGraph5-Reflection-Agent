from typing import TypedDict,Annotated

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END,StateGraph
from langgraph.graph.message import add_messages # reducer function, just adds a message to the queue
                                                # the reducer is basically how we want to update the state

from chains import generate_chain,reflect_chain

class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]

REFLECT = "reflect"
GENERATE = "generate"

#Prompt Engineering technique in which the history is taken into account
def generation_node(state:MessageGraph):
    return {"messages":[generate_chain.invoke({"messages":state["messages"]})]}

def reflection_node(state:MessageGraph):
    res = reflect_chain.invoke({"messages":state["messages"]})
    return {"messages":[HumanMessage(content=res.content)]} #We aim to better result because LLM are designed for human interaction

builder = StateGraph(state_schema=MessageGraph) #tell LangGraph what will be the state
builder.add_node(GENERATE,generation_node)
builder.add_node(REFLECT,reflection_node)
builder.set_entry_point(GENERATE)

def should_continue(state:MessageGraph):
    if len(state["messages"]) > 6:
        return END
    return REFLECT

builder.add_conditional_edges(GENERATE,should_continue, path_map={END:END,REFLECT:REFLECT})
builder.add_edge(REFLECT,GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())

def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.

if __name__ == '__main__':
    print_hi('Hello LangGraph NEW')
    inputs = HumanMessage(content="""Make this tweet better:"
                                       @LangChainAI
               — newly Tool Calling feature is seriously underrated.

               After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

               Made a video covering their newest blog post

                                     """)
    response = graph.invoke(inputs)

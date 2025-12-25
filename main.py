from typing import List, Sequence

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, MessageGraph

from chains import generate_chain, reflect_chain

REFLECT = 'REFLECT'
GENERATE = 'GENERATE'

def generation_node(state:Sequence[BaseMessage]):
    return generate_chain.invoke({"messages": state})

#sending a message to the LLM impersonating a human
def reflect_node(state:Sequence[BaseMessage])->List[BaseMessage]:
    res =  reflect_chain.invoke({"messages": state})
    return [HumanMessage(content=res.content)]

builder = MessageGraph()
builder.add_node(GENERATE,generation_node)
builder.add_node(REFLECT,reflect_node)
builder.set_entry_point(GENERATE)

def should_continue(state:List[BaseMessage]):
    if len(state) > 6:
        return END
    return REFLECT

builder.add_conditional_edges(GENERATE,should_continue,{END:END,REFLECT:REFLECT})
builder.add_edge(REFLECT,GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())
graph.get_graph().print_ascii()



def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('Hello LangGraph')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/

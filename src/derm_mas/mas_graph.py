from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from langgraph.graph import StateGraph, START, END
from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages

from derm_mas.agents import *

from typing import Annotated
from pydantic import BaseModel, Field

class MessagesState(BaseModel):
    messages: Annotated[list[AnyMessage],add_messages] = Field(default_factory=list)
    image_b64: str = ""
    discussion_rounds: int = 0

def build_graph():
    graph = StateGraph(MessagesState)
    graph.add_node("text agent",text_agent)
    graph.add_node("vision agent",vision_agent)
    graph.add_node("combiner",combiner)
    graph.add_node("deliberator",deliberator_agent)

    graph.add_edge(START,"text agent")
    graph.add_edge(START,"vision agent")
    graph.add_edge(["text agent","vision agent"],"combiner")
    graph.add_edge("combiner","deliberator")
    graph.add_edge("deliberator",END)

    app = graph.compile()
    return app


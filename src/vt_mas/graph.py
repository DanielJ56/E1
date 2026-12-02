from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from langgraph.graph import StateGraph, START, END
from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages

from vt_mas.agents import *

from typing import Annotated, Optional
from pydantic import BaseModel, Field

class MessagesState(BaseModel):
    user_prompt: Optional[AnyMessage] = None
    vision_message: Optional[AnyMessage] = None
    text_message: Optional[AnyMessage] = None
    image_b64: str = ""

def build_graph():
    graph = StateGraph(MessagesState)
    graph.add_node("text agent",text_agent)
    graph.add_node("vision agent",vision_agent)

    graph.add_edge(START,"text agent")
    graph.add_edge(START,"vision agent")
    graph.add_edge(["text agent","vision agent"],END)

    app = graph.compile()
    return app


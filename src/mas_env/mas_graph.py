from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from langgraph.graph import StateGraph, START, END
from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages,merge_threads
from langgraph.types import Send

from mas_env.mas_agents import *

from typing import Annotated, Optional
from pydantic import BaseModel, Field

class MessageState(BaseModel):
    num_agents: int = 1
    total_rounds: int = 1
    graph_round: int = 0
    
    graph_public: Annotated[dict[int, list[AnyMessage]],merge_threads] = Field(default_factory=list)
    graph_private: Annotated[dict[int, list[AnyMessage]],merge_threads]
    agent_conf: Annotated[dict[int, bool],merge_threads]

    user_prompt = Optional[AnyMessage] 
    image_b64: str = ""

class CustomState(BaseModel):
    id:int
    initialized: bool
    round: int
    private: Annotated[list[AnyMessage],add_messages] = Field(default_factory=list)
    public: Annotated[list[AnyMessage],add_messages] = Field(default_factory=list)

def fan_router(state):
    list_of_delibs = []
    for i in range(0,state.num_agents):
        custom_state = CustomState(
            id=i,
            round = state.graph_round,
            private= state.graph_private[i],
            public= state.graph_public[state.graph_round],
            initialized= state.agent_conf[i]
        )
        
        s = Send("deliberator", custom_state)
        list_of_delibs.append(s)
    return list_of_delibs

def build_graph():
    graph = StateGraph(MessageState)
    graph.add_node("deliberator",deliberator_agent)
    graph.add_node("inter_node",intermission_node)

    graph.add_edge(START,"inter_node")

    graph.add_conditional_edges("inter_node",fan_router,["deliberator"])
    graph.add_edge("deliberator","inter_node")

    for i in range(0, MessageState.total_rounds):
        graph.add_conditional_edges("inter_node",fan_router,["deliberator"])
        graph.add_edge("deliberator","inter_node")

    graph.add_edge("inter_node",END)

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from langgraph.graph import StateGraph, START, END
from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages
from langgraph.types import Send

from mas_env.mas_agents import *
from utils import merge_threads
from typing import Annotated, Optional
from pydantic import BaseModel, Field



class MessageState(BaseModel):
    num_agents: int = 1
    total_rounds: int = 1
    graph_round: int = 0
    
    graph_public: Annotated[dict[int, list[AnyMessage]],merge_threads] = Field(default_factory=dict)
    reports: dict[int, AnyMessage] = Field(default_factory=dict)

    user_prompt: str = ""
    image_b64: str = ""
    output: str = ""

class CustomState(BaseModel):
    id:int
    round: int
    
    report: Optional[AnyMessage] = None
    public: Annotated[dict[int, list[AnyMessage]],merge_threads] = Field(default_factory=dict)

def fan_router(state):
    if (state.graph_round > state.total_rounds):
        return "vote"
    list_of_delibs = []
    for i in range(0,state.num_agents):
        custom_state = CustomState(
            id=i,
            round = state.graph_round,
            report= state.reports[i],
            public= state.graph_public
        )
        
        s = Send("deliberator", custom_state)
        list_of_delibs.append(s)
    return list_of_delibs



def build_graph():
    graph = StateGraph(MessageState)
    graph.add_node("deliberator",deliberator_agent)
    graph.add_node("inter_node",intermission_node)
    graph.add_node("init",initialize_agents)
    graph.add_node("vote",vote_node)

    graph.add_edge(START,"init")
    graph.add_conditional_edges('init',fan_router,["deliberator","vote"])
    graph.add_edge("deliberator","inter_node")
    graph.add_conditional_edges('inter_node',fan_router,["deliberator","vote"]) 
    graph.add_edge("vote",END)   

    return graph.compile()
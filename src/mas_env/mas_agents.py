import json 
from collections import defaultdict
from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from utils import format_diagnosis,format_conversation,find_messages,set_perspective,schema, delib_schema

from vt_mas.graph import build_graph
load_dotenv()


def invoke_vt(state):
    app = build_graph()
    vt_outputs = app.invoke(
        {
            "user_prompt": HumanMessage(content=state.user_prompt),
            "image_b64":state.image_b64
        }
    )
    return vt_outputs

def deliberator_agent(state,runtime):
    cfg = runtime.context


    message_list = [state.report]
    message_list.extend(format_conversation(state))

    
    message_list.append(HumanMessage(content=cfg.DELIBERATOR_AGENT_USER))
    
    public_agent = create_agent(
            model=ChatAnthropic(model = cfg.model),
            system_prompt=cfg.DELIBERATOR_AGENT_SYSTEM,
            response_format=delib_schema
    )

    response_public = public_agent.invoke({"messages": message_list})["messages"][-1]
    response_public.additional_kwargs.update({
            "round":state.round,
            "name":state.id
        })
    
    deliberator_public_response = HumanMessage(
        content=response_public.content,
        additional_kwargs=response_public.additional_kwargs,
        response_metadata=response_public.response_metadata)
    
    return {"graph_public": {state.round:[deliberator_public_response]}}

def initialize_agents(state,runtime):
    cfg = runtime.context
    reports = {}
    for i in range(0,state.num_agents):
        response = invoke_vt(state)
        text = response["text_message"].content
        vision = response["vision_message"].content
        string = text + vision

        reports[i] = HumanMessage(content=string,
                                  additional_kwargs = {
                                      "name":i
                                      })
    return {"reports": reports}

def intermission_node(state):
    return {"graph_round":state.graph_round + 1}

#---------Ai----------#
def vote_node(state):
    votes = defaultdict(int)
    conf = defaultdict(list)
    top_3 = defaultdict(int)

    for m in state.graph_public[state.total_rounds]:
        message = json.loads(m.content)
        diagnosis = message["top_diagnosis"].strip().lower()
        votes[diagnosis] += 1
        conf[diagnosis].append(message["top_diagnosis_confidence"])
        for rank, dx in enumerate(message["top_3_diff"]):
            top_3[dx.strip().lower()] += 3 - rank

    result = max(
        votes,
        key=lambda dx: (votes[dx], top_3[dx], sum(conf[dx]) / len(conf[dx]), dx),
    )
    return {"output": result}
#--------------END-----------#
        
        

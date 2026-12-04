from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from mas_shared.utils import format_diagnosis,format_conversation,find_messages,set_perspective,schema
from mas_shared import config

from vt_mas.graph import build_graph
load_dotenv()
model = ChatAnthropic(model = config.model)


def invoke_vt(state):
    app = build_graph()
    vt_outputs = app.invoke(
        {
            "user_prompt": HumanMessage(content=state.user_prompt),
            "image_b64":state.image_b64
        }
    )
    return vt_outputs

def deliberator_agent(state):


    
    message_list = format_conversation(state)

    
    message_list.append(HumanMessage(content=config.DELIBERATOR_AGENT_USER))
    
    agent = create_agent(
            model=model,
            system_prompt=config.DELIBERATOR_AGENT_SYSTEM,
            response_format=schema,
            tools=[{"type": config.web_search, "name": "web_search", "max_uses": 3}]
    )

    #What's the difference between the agent thinking and talking to others beside the prompt containing
    #conversation details?
    response_private = agent.invoke({"messages": message_list})
    response_public = agent.invoke({"messages": message_list}) 
    deliberator_public_response = HumanMessage(
        content = format_diagnosis(response_public["structured_response"]),
        additional_kwargs = {
            "round":state.round,
            "name":state.id
        })
    
    deliberator_private_response = AIMessage(
        content = format_diagnosis(response_private["structured_response"]),
        additional_kwargs = {
            "round":state.round,
            "name":state.id

        })
    
    return {"graph_public": {state.round + 1:[deliberator_public_response]},
            "graph_private": {state.id: [deliberator_private_response]}}

def initialize_agents(state):
    agents = {}
    for i in range(0,state.num_agents):
        response = invoke_vt(state)
        text = response["text_message"].content
        vision = response["vision_message"].content
        string = f"Text Agent: {text}\n" + f"Vision Agent: {vision}\n"
        agents[i] = [HumanMessage(content=string,
                                  additional_kwargs = {
                                      "name":i
                                      })]
    return {"graph_private": agents}

def intermission_node(state):
    return {"graph_round":state.graph_round + 1}

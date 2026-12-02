from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from mas_shared.utils import format_diagnosis,find_messages,set_perspective,schema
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
    if (not state.initialized):
        response = invoke_vt(state)
        text = response["text_message"]
        vision = response["vision_message"]
        string = f"Text Agent: {text}\n" + f"Vision Agent: {vision}\n"
        state.private.append(HumanMessage(content=string))
    
    message_list = [state.private[0]]

    for i in range(1,state.round+1):
        message_list.append(state.private[i])
        pub_messages = state.public
        pub_messages = set_perspective(pub_messages,state.id)
        message_list.extend(pub_messages)
    message_list.append(HumanMessage(content=config.DELIBERATOR_AGENT_USER))
    
    human_prompt = HumanMessage(content=message_list)
    agent = create_agent(
            model=model,
            system_prompt=config.DELIBERATOR_AGENT_SYSTEM,
            response_format=schema,
            tools=[{"type": config.web_search, "name": "web_search", "max_uses": 3}]
    )

    response_outputs = agent.invoke({"messages": [human_prompt]})

    deliberator_public_response = HumanMessage(
        content = format_diagnosis(response_outputs["structured_response"],
        additional_kwargs = {
            "round":state.round,
            "name":state.id
        }))
    deliberator_private_response = AIMessage(
        content = format_diagnosis(response_outputs["structured_response"],
        additional_kwargs = {
            "round":state.round,
            "name":state.id

        }))
    
    return {"graph_public": {state.id:[deliberator_public_response]},
            "graph_private": {state.id: [deliberator_private_response]},
            "agent_conf":{state.id:True}}

def intermission_node(state):
    return {"round":state.round + 1}

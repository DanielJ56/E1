from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from mas_shared.utils import format_diagnosis, schema


load_dotenv()

def text_agent(state,runtime):
    #TODO Change this to only take the text when you have time
    cfg = runtime.context
    human_prompt = state.user_prompt
    agent = create_agent(
        model=ChatAnthropic(model = cfg.model),
        system_prompt=cfg.TEXT_AGENT_SYSTEM,
        response_format=schema,
        tools=[{"type": cfg.web_search, "name": "web_search", "max_uses": 3}]
        #Need to decide on which tools
    )
    response_outputs = agent.invoke({"messages": [human_prompt]})
    response = AIMessage(content=format_diagnosis(response_outputs["structured_response"]))
    return {"text_message":response}

def vision_agent(state,runtime):
    cfg = runtime.context

    image = {
        "type": "image",
        "base64": state.image_b64,
        "mime_type": "image/png",
    }
    
    text = {"type": "text", "text": cfg.VISION_AGENT_USER}
    human_prompt = HumanMessage(content=[image,text])
    agent = create_agent(
        model=ChatAnthropic(model = cfg.model),
        system_prompt=cfg.VISION_AGENT_SYSTEM,
        response_format=schema,
        tools=[{"type": cfg.web_search, "name": "web_search", "max_uses": 3}]

    )
    response_outputs = agent.invoke({"messages": [human_prompt]})
    response = AIMessage(content=format_diagnosis(response_outputs["structured_response"]))
    return {"vision_message":response}

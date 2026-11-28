from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from derm_mas.utils import format_diagnosis,find_model_message
from derm_mas import config
from typing import Literal

class schema(BaseModel):
    top_diagnosis:str = Field(description="The single most likely diagnosis given the information available")
    top_diagnosis_confidence: int = Field(ge=0, le=100, description="The confidence that the top_diagnosis provided is correct, rated from 0 to 100, with 0 being a random guess and 100 being absolutely certain")
    top_3_diff: list[str] = Field(min_length=3, max_length=3, description="Your top 3 most likely skin conditions, order from most likely to least")
    case_findings: str = Field(description="Description of case findings the diagnosis relied on, with source labeled")
    #Are we certain that we want to use this schema for everything? Do we want the T and V to choose from the select list of conditions as well? Is the same true for differential?
    #Is case findings supposed to be reasoning? It is generally better to include reasoning first. But this doesn't make sense given the structure

load_dotenv()
model = ChatAnthropic(model = config.model)

def text_agent(state):
    human_prompt = state.messages[-1]
    agent = create_agent(
        model=model,
        system_prompt=config.TEXT_AGENT_SYSTEM,
        response_format=schema,
        tools=[{"type": config.web_search, "name": "web_search", "max_uses": 3}]
        #Need to decide on which tools

    )
    response_outputs = agent.invoke({"messages": [human_prompt]})
    response = AIMessage(content=format_diagnosis(response_outputs["structured_response"]))
    response.name = "Text Agent"
    return {"messages":[response]}

def vision_agent(state):
    image = {
        "type": "image",
        "base64": state.image_b64,
        "mime_type": "image/png",
    }
    
    text = {"type": "text", "text": config.VISION_AGENT_USER}
    human_prompt = HumanMessage(content=[image,text,])
    agent = create_agent(
        model=model,
        system_prompt=config.VISION_AGENT_SYSTEM,
        response_format=schema,
        tools=[{"type": config.web_search, "name": "web_search", "max_uses": 3}]

    )
    response_outputs = agent.invoke({"messages": [human_prompt]})
    response = AIMessage(content=format_diagnosis(response_outputs["structured_response"]))
    response.name = "Vision Agent"
    return {"messages":[response]}

def combiner(state):
    text_response = find_model_message("Text Agent",state.messages)[-1].content
    vision_response = find_model_message("Vision Agent",state.messages)[-1].content

    combined_prompt = config.DELIBERATOR_AGENT_USER + "\nText Agent:\n" + text_response + "\nVision Agent:\n" + vision_response    
    deliberator_prompt = HumanMessage(content=combined_prompt)
    return {"messages":[deliberator_prompt]}

def deliberator_agent(state):
    human_prompt = state.messages[-1]
    agent = create_agent(
            model=model,
            system_prompt=config.DELIBERATOR_AGENT_SYSTEM,
            response_format=schema
        )
    response_outputs = agent.invoke({"messages": [human_prompt]})
    response = AIMessage(content=format_diagnosis(response_outputs["structured_response"]))
    return {"messages":[response]}
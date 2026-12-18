from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field
import re
import json
import random
from langgraph.graph.message import add_messages

def format_diagnosis(m,name="") -> str:
    m = json.loads(m)
    return (
        f"{name}: \n"
        f"top_diagnosis: {m['top_diagnosis']}\n"
        f"top_diagnosis_confidence: {m['top_diagnosis_confidence']}/100\n"
        f"top_3_diff: {', '.join(m['top_3_diff'])}\n"
        f"reasoning: {m['case_findings']}\n\n"
    )

def format_conversation(state):

    conversation = []
    for i in range(0,state.round):

        pub_messages = state.public.get(i, [])
        pub_messages = set_perspective(pub_messages,state.id)
        own_messages = find_messages(pub_messages,state.id)
        pub_messages = [m for m in pub_messages if m not in own_messages]
        random.shuffle(pub_messages)
        conversation.extend(own_messages)
        conversation.extend(pub_messages)
        
    return conversation

def find_messages(message_list,id):
    messages = []
    for m in message_list:
        if (m.additional_kwargs.get("name") == id):
            messages.append(m)
    return messages


#Do we want the agent to think every other message is from human? Or just have a message log with names?
def set_perspective(message_list,pers):
    for i,message in enumerate(message_list):
        if (message.additional_kwargs["name"] == pers):
            message_list[i] = AIMessage(content=message.content,
                                        additional_kwargs=message.additional_kwargs,
                                        response_metadata=message.response_metadata
                                        )
        else:
            message_list[i] = HumanMessage(content = format_diagnosis(message.content,message.additional_kwargs.get("name")),
                                           additional_kwargs=message.additional_kwargs,
                                           response_metadata=message.response_metadata)
            
#They aren't really talking to each other, they are just posting in a public forum and reading off of that forum
#should the agent's own message come last?
    return message_list

class schema(BaseModel):
    case_findings: str = Field(description="Step by step explanation for the choice of top diagnosis")
    top_diagnosis_confidence: int = Field(ge=0, le=100, description="The confidence that the top_diagnosis provided is correct, rated from 0 to 100, with 0 being a random guess and 100 being absolutely certain")
    top_3_diff: list[str] = Field(min_length=3, max_length=3, description="Your top 3 most likely skin conditions, order from most likely to least")
    top_diagnosis:str = Field(description="The single most likely diagnosis")

    #Are we certain that we want to use this schema for everything? Do we want the T and V to choose from the select list of conditions as well? Is the same true for differential?
    #Is case findings supposed to be reasoning? It is generally better to include reasoning first. But this doesn't make sense given the structure

class delib_schema(BaseModel):
    private_reasoning: str = Field(description="private thoughts on the discussion and medical details, not visible to the group.")
    case_findings: str = Field(description="Step by step explanation for the choice of top diagnosis")
    top_diagnosis_confidence: int = Field(ge=0, le=100, description="The confidence that the top_diagnosis provided is correct, rated from 0 to 100, with 0 being a random guess and 100 being absolutely certain")
    top_3_diff: list[str] = Field(min_length=3, max_length=3, description="Your top 3 most likely skin conditions, order from most likely to least")
    top_diagnosis:str = Field(description="The single most likely diagnosis")

#------------AI helper functions----------------#
def merge_threads(left: dict, right: dict) -> dict:
    merged = dict(left)
    for key, msgs in right.items():
        merged[key] = add_messages(merged.get(key, []), msgs)
    return merged
#------------END----------------#
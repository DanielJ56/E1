from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field
import re

from langgraph.graph.message import add_messages

def format_diagnosis(m) -> str:
    return (
        f"top_diagnosis: {m.top_diagnosis}\n"
        f"top_diagnosis_confidence: {m.top_diagnosis_confidence}/100\n"
        f"top_3_diff: {', '.join(m.top_3_diff)}\n"
        f"case_findings: {m.case_findings}\n"
    )

def format_conversation(state):
    #add state private 0
    conversation = [state.private[0]]
    for i in range(1,state.round+1):
        #[private_r0]
        conversation.append(state.private[i])
        pub_messages = state.public.get(i, [])
        #[private_0, public_r01, public_r02, public_r03]
        pub_messages = set_perspective(pub_messages,state.id)
        #[private_0, public_r01, Self_message_r02, public_r03]
        conversation.extend(pub_messages)
    return conversation

def find_messages(message_list,id):
    #NOT NEEDED
    return []

#Do we want the agent to think every other message is from human? Or just have a message log with names?
def set_perspective(message_list,pers):
    for i,message in enumerate(message_list):
        if (message.additional_kwargs["name"] == pers):
            message_list[i] = AIMessage(content=message.content,
                                        additional_kwargs = {
                                            "round":message.additional_kwargs["round"],
                                            "name":message.additional_kwargs["name"]
                                            }
                                        )
        else: 
            message_list[i] = HumanMessage(content=f"Agent {message.additional_kwargs['name']}: " + message.content,
                                            additional_kwargs = {
                                            "round":message.additional_kwargs["round"],
                                            "name":message.additional_kwargs["name"]
                                            }
                                        )
#They aren't really talking to each other, they are just posting in a public forum and reading off of that forum
#should the agent's own message come last?
    return message_list

class schema(BaseModel):
    case_findings: str = Field(description="Description of medical reasoning, citing evidence for how you came to the answers.")
    top_diagnosis_confidence: int = Field(ge=0, le=100, description="The confidence that the top_diagnosis provided is correct, rated from 0 to 100, with 0 being a random guess and 100 being absolutely certain")
    top_3_diff: list[str] = Field(min_length=3, max_length=3, description="Your top 3 most likely skin conditions, order from most likely to least")
    top_diagnosis:str = Field(description="The single most likely diagnosis given the information available")

    #Are we certain that we want to use this schema for everything? Do we want the T and V to choose from the select list of conditions as well? Is the same true for differential?
    #Is case findings supposed to be reasoning? It is generally better to include reasoning first. But this doesn't make sense given the structure



#------------AI helper functions----------------#
def merge_threads(left: dict, right: dict) -> dict:
    merged = dict(left)
    for key, msgs in right.items():
        merged[key] = add_messages(merged.get(key, []), msgs)
    return merged
#------------END----------------#
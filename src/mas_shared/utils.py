from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field
import re

def format_diagnosis(m) -> str:
    return (
        f"top_diagnosis: {m.top_diagnosis}\n"
        f"top_diagnosis_confidence: {m.top_diagnosis_confidence}/100\n"
        f"top_3_diff: {', '.join(m.top_3_diff)}\n"
        f"case_findings: {m.case_findings}\n"
    )

def find_messages(message_list,id):
    #NOT NEEDED
    return []

def set_perspective(message_list,pers):
    for i,message in enumerate(message_list):
        if (message.additional_kwargs["name"] == pers):
            message_list[i] = AIMessage(content=message.content,
                                        additional_kwargs = {
                                            "round":message.additional_kwargs["round"],
                                            "name":message.additional_kwargs["name"]
                                            }
                                        )

    return message_list

class schema(BaseModel):
    top_diagnosis:str = Field(description="The single most likely diagnosis given the information available")
    top_diagnosis_confidence: int = Field(ge=0, le=100, description="The confidence that the top_diagnosis provided is correct, rated from 0 to 100, with 0 being a random guess and 100 being absolutely certain")
    top_3_diff: list[str] = Field(min_length=3, max_length=3, description="Your top 3 most likely skin conditions, order from most likely to least")
    case_findings: str = Field(description="Description of case findings the diagnosis relied on, with source labeled")
    #Are we certain that we want to use this schema for everything? Do we want the T and V to choose from the select list of conditions as well? Is the same true for differential?
    #Is case findings supposed to be reasoning? It is generally better to include reasoning first. But this doesn't make sense given the structure

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import re

def format_diagnosis(m) -> str:
    return (
        f"top_diagnosis: {m.top_diagnosis}\n"
        f"top_diagnosis_confidence: {m.top_diagnosis_confidence}/100\n"
        f"top_3_diff: {', '.join(m.top_3_diff)}\n"
        f"case_findings: {m.case_findings}\n"
    )

def find_model_message(name, messages):
    return [m for m in messages if m.name == name]


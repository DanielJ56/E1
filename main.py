import os
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import base64
import operator
import pandas as pd


from vt_mas import graph
from mas_env import mas_graph


#----------AI Helper Code------------#
#TODO REVIEW 
def display_conversation(result):
    private = result["graph_private"]   # agent -> [report, answer r0, answer r1, ...]
    public = result["graph_public"]     # round + 1 -> [posts]
    n = max(len(msgs) for msgs in private.values())
    conversation = []
    for i in range(n):
        for agent_id in sorted(private):
            conversation.append(private[agent_id][i])
        conversation.extend(public.get(i, []))
    return conversation
#----------END-----------#


app = mas_graph.build_graph()

folder = "test_image" 
prompts = pd.read_csv("data/prompts/scin_prompts.csv")
rows = []

public_rows = []
agent_rows = {}   # agent id -> list of rows

for filename in os.listdir(folder):
    prompt = prompts.loc[filename == prompts["image"], "text"].iloc[0]
    with open(os.path.join(folder, filename), "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    result = app.invoke(
        {
            "num_agents": 2,
            "total_rounds": 2,
            "user_prompt": prompt,
            "image_b64": image_data
        }
    )
    #--------------AI------------#
    #TODO review
    # Public sheet: one row per image, one column per speaker + round
    public_row = {"image": filename, "text": prompt}
    for msgs in result["graph_public"].values():
        for msg in sorted(msgs, key=lambda m: m.additional_kwargs["name"]):
            public_row[f"Agent {msg.additional_kwargs['name']} R{msg.additional_kwargs['round']}"] = msg.content
    public_rows.append(public_row)

    # Agent sheets: one row per image, one column per round
    for agent_id, msgs in result["graph_private"].items():
        row = {"image": filename, "text": prompt, "Report": msgs[0].content}
        for msg in msgs[1:]:
            row[f"R{msg.additional_kwargs['round']}"] = msg.content
        agent_rows.setdefault(agent_id, []).append(row)

with pd.ExcelWriter("results.xlsx") as writer:
    pd.DataFrame(public_rows).to_excel(writer, sheet_name="Public", index=False)
    for agent_id in sorted(agent_rows):
        pd.DataFrame(agent_rows[agent_id]).to_excel(writer, sheet_name=f"Agent {agent_id}", index=False)
#--------------END--------------#


"""
for filename in os.listdir(folder):
    prompt = prompts.loc[filename == prompts["image"],"text"].iloc[0]
    with open(os.path.join(folder, filename), "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    result = app.invoke(
        {
            "num_agents":2,
            "total_rounds":2,
            "user_prompt": prompt,
            "image_b64":image_data
        }
    )
    for msg in display_conversation(result):
        who = msg.additional_kwargs.get("name")
        kind = "private" if isinstance(msg, AIMessage) else "public/report"
        print(f"Agent {who} [{kind}]: {msg.content}")


#pd.DataFrame(rows).to_csv("fake_arm_results.csv", index=False)
"""

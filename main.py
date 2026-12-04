import os
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import base64
import operator
import pandas as pd


from vt_mas import graph
from mas_env import mas_graph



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

app = mas_graph.build_graph()

folder = "test_image"   # your folder path
prompt = "The condition started two weeks ago as a small, dry patch and has spread across both inner elbows and the back of my neck. It appears red, dry, and scaly, with intense itching and some scratch marks. The itching is constant but particularly severe at night, regularly disrupting my sleep. I would rate its severity as 7/10."
rows = []

for filename in os.listdir(folder):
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

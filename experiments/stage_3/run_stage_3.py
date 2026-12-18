import os
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import base64
import operator
import pandas as pd
import config_stage_3 as cfg
from mas_env import mas_graph

images = cfg.IMAGES_DIR
clinical_path = cfg.SCIN_HX_DIR

prompts = pd.read_csv(clinical_path)

app = mas_graph.build_graph()

public_rows = []
agent_rows = {}   # agent id -> list of rows

for filename in os.listdir(images):
    prompt = prompts.loc[filename == prompts["image"], "text"].iloc[0]
    prompt = cfg.TEXT_AGENT_USER + prompt
    with open(os.path.join(images, filename), "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

        result = app.invoke(
                {
                    "num_agents": 2,
                    "total_rounds": 2,
                    "user_prompt": prompt,
                    "image_b64": image_data
                },
                context=cfg
            )

#TODO change this to a langsmith setup once data_pipeline is done.
#Setup should use langsmith evaluator to produce answers and results


    #--------------AI------------#
    #TODO review
    # Public sheet: one row per image, one column per speaker + round
    public_row = {"image": filename, "text": prompt}
    for msgs in result["graph_public"].values():
        for msg in sorted(msgs, key=lambda m: m.additional_kwargs["name"]):
            public_row[f"Agent {msg.additional_kwargs['name']} R{msg.additional_kwargs['round']}"] = msg.content
    public_rows.append(public_row)

    # Agent sheets: one row per image, one column per round
    for agent_id, report in result["reports"].items():
        row = {"image": filename, "text": prompt, "Report": report.content}
        for rnd, msgs in result["graph_public"].items():
            for msg in msgs:
                if msg.additional_kwargs["name"] == agent_id:
                    row[f"R{rnd}"] = msg.content
        agent_rows.setdefault(agent_id, []).append(row)

with pd.ExcelWriter("results.xlsx") as writer:
    pd.DataFrame(public_rows).to_excel(writer, sheet_name="Public", index=False)
    for agent_id in sorted(agent_rows):
        pd.DataFrame(agent_rows[agent_id]).to_excel(writer, sheet_name=f"Agent {agent_id}", index=False)
import os
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import base64
import operator
import pandas as pd
import config_stage_1 as cfg
from vt_mas import graph
...

images = cfg.IMAGES_DIR
clinical_path = cfg.SCIN_HX_DIR

prompts = pd.read_csv(clinical_path)

app = graph.build_graph()

public_rows = []
agent_rows = {}   # agent id -> list of rows

for filename in os.listdir(images):
    prompt = prompts.loc[filename == prompts["image"], "text"].iloc[0]
    with open(os.path.join(images, filename), "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

        result = app.invoke(
                {
                    "user_prompt": HumanMessage(content=prompt),
                    "image_b64": image_data
                },
                context=cfg
            )

    public_rows.append([filename, prompt, result['vision_message'].content, result['text_message'].content])    
pd.DataFrame(public_rows).to_csv("results_stage_1.csv",header=['image_name', 'prompt', 'vision_agent_response','text_agent_response'], index=False)
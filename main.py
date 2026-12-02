import os
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import base64
import operator
import pandas as pd
from vt_mas import graph

app = graph.build_graph()

folder = "test_images"   # your folder path
prompt = "The condition started two weeks ago as a small, dry patch and has spread across both inner elbows and the back of my neck. It appears red, dry, and scaly, with intense itching and some scratch marks. The itching is constant but particularly severe at night, regularly disrupting my sleep. I would rate its severity as 7/10."
rows = []
for filename in os.listdir(folder):
    with open(os.path.join(folder, filename), "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    result = app.invoke(
        {
            "user_prompt": HumanMessage(content=prompt),
            "image_b64":image_data
        }
    )
    print(f"Vision Agent: {result['vision_message']}\n")
    print(f"Text Agent: {result['text_message']}")


#pd.DataFrame(rows).to_csv("fake_arm_results.csv", index=False)

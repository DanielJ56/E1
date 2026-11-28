import os
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import base64
import operator
import pandas as pd
from derm_mas import mas_graph

app = mas_graph.build_graph()

folder = "test_images"   # your folder path
prompt = "4 week onset, Itchiness, painful"
rows = []
for filename in os.listdir(folder):
    with open(os.path.join(folder, filename), "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    result = app.invoke(
        {
            "messages": [HumanMessage(content=prompt)],
            "image_b64":image_data,
            "discussion_rounds": 0
        }
    )
    print(result["messages"][-1])
    rows.append(result["messages"][-1])

pd.DataFrame(rows).to_csv("fake_arm_results.csv", index=False)

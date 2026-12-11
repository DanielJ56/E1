import csv
import os
import pandas as pd
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
PROMPTS_DIR = os.path.join(DATA_DIR, "prompts")
IMAGES_DIR = os.path.join(DATA_DIR, "images/pads")

pads_data = os.path.join(SCRIPT_DIR, "metadata.csv")
df = pd.read_csv(pads_data)
prompts = []
image_col = ["img_id"]

lesion_cols = {
    "itch": "itchy",
    "grew":"growing",
    "hurt":"painful",
    "changed":"changing",
    "bleed":"bleeding",
    "elevation":"elevated"
}

hx_cols = {
    "smoke": "smoking",
    "drink":"drinking",
    "pesticide":"pesticide exposure",
    "skin_cancer_history":"previous skin cancer",
    "cancer_history": "previous non-skin cancer"
}

access_cols = {
    "has_piped_water": "no piped water",
    "has_sewage_system":"no sewage system"
}
for image in os.listdir(IMAGES_DIR):
    row = df[(df["img_id"] == image)].iloc[0]
    prompt = (f"{row['age']} year old {row['gender']} patient with background of " 
              f"{row['background_father']} and {row['background_mother']} descent presents with a lesion "
              f"in the {row['region']} region described as ")

    lesion_symp = [lesion_cols[key] for key in lesion_cols if row[key] == "True"]
    prompt += ", ".join(lesion_symp) if lesion_symp else "undescribed"

    prompt += ". patient has a history of "
    hx = [hx_cols[key] for key in hx_cols if row[key] == "True"]
    prompt += ", ".join(hx) if hx else "unknown history"

    prompt += ". patient has access to "
    access = [access_cols[key] for key in access_cols if row[key] == "False"]
    prompt += ", ".join(access) if access else "normal water utilities"
    prompt += "."
    prompts.append([image,prompt])

pd.DataFrame(prompts,columns=["image", "text"]).to_csv(os.path.join(PROMPTS_DIR,"pads_prompts.csv"),header=True,index=False)

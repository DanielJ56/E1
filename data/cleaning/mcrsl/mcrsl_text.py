import csv
import os
import pandas as pd
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
PROMPTS_DIR = os.path.join(DATA_DIR, "prompts")
IMAGES_DIR = os.path.join(DATA_DIR, "images/mcrsl")

images = os.path.join(SCRIPT_DIR, "image.xlsx")
lesions = os.path.join(SCRIPT_DIR, "lesion.xlsx")
subjects = os.path.join(SCRIPT_DIR,"subject.xlsx")

dfi = pd.read_excel(images)
dfl = pd.read_excel(lesions)
dfs = pd.read_excel(subjects)
prompts = []


chx_cols = {
    "h_cancer": "non-skin cancer",
    "h_skin_cancer":"skin cancer",
    "h_skin_cancer_relatives":"family history of skin cancer",
    "organ_transplant":"organ transplant recipient", 
    "immunosuppresion":"immunosuppression",
    "sunbed":"sunbed use"
}

for image in os.listdir(IMAGES_DIR):
    image_id = os.path.splitext(image)[0]
    lesion_id = dfi[dfi["image_id"] == image_id].iloc[0]["lesion_id"]
    lesion = dfl[dfl["lesion_id"]== lesion_id].iloc[0]
    subject_id = lesion["subject_id"]
    subject = dfs[dfs["subject_id"]==subject_id].iloc[0]

    prompt = (f"A {subject['age']} year old {subject['sex']} patient with height of {subject['height']} and "
              f"weight of {subject['weight']} presents with a lesion in the {lesion['location']} region with"
              f" diameter of {lesion['diameter']}mm. ")
    prompt += f"Patient skin reaction when exposed to sunlight is {subject['skin_reaction_to_sun']}. "
    prompt += (f"Patient had {subject['moles_body_18']} number of moles at age 18 and presents with {subject['moles_body']} number of moles. ")

    if (subject['moles_bigger_5mm']== 'No'):
        prompt += "Moles bigger than 5mm were not present. "
    elif (subject['moles_bigger_5mm']== 'Yes'):
        prompt += "Moles bigger than 5mm were present. "

    if (subject['moles_bigger_20cm'] == 'No'):
        prompt += "Moles bigger than 20cm were not present. "
    elif (subject['moles_bigger_20cm'] == 'Yes'):
        prompt += "Moles bigger than 20cm were present. "

    if pd.notna(subject['sunburn_age']):
        prompt += f"Patient experienced sunburn at ages {subject['sunburn_age']}. "
    else: 
        prompt += f"Patient is not known to have experienced sunburn. "

    prompt += f"Patient history reveals history of "
    chx_symp = [chx_cols[key] for key in chx_cols if subject[key] == "Yes"]
    prompt += ", ".join(chx_symp) if chx_symp else "undescribed"

    prompt += "."
    prompts.append([image,prompt])

pd.DataFrame(prompts,columns=["image", "text"]).to_csv(os.path.join(PROMPTS_DIR,"mcrsl_prompts.csv"),header=True,index=False)

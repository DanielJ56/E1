import csv
import os
import pandas as pd
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
PROMPTS_DIR = os.path.join(DATA_DIR, "prompts")
IMAGES_DIR = os.path.join(DATA_DIR, "images/scin")

scin_data = os.path.join(SCRIPT_DIR, "scin_data_raw.csv")


df = pd.read_csv(scin_data)
prompts = []
image_cols = ["image_1_path", "image_2_path", "image_3_path"]
location_cols = {
    "body_parts_head_or_neck":"head or neck",
    "body_parts_arm":"arm",
    "body_parts_palm":"palm",
    "body_parts_back_of_hand":"back of hand",
    "body_parts_torso_front":"front torso",
    "body_parts_torso_back":"back torso",
    "body_parts_genitalia_or_groin":"genitalia or groin",
    "body_parts_buttocks":"buttocks",
    "body_parts_leg":"leg",
    "body_parts_foot_top_or_side":"top or side of foot",
    "body_parts_foot_sole":"sole of foot"
}

lesion_cols = {
    "condition_symptoms_bothersome_appearance": "bothersome in appearance",
    "condition_symptoms_bleeding":"bleeding",
    "condition_symptoms_increasing_size":"increasing in size",
    "condition_symptoms_darkening":"darkening",
    "condition_symptoms_itching":"itching",
    "condition_symptoms_burning":"burning",
    "condition_symptoms_pain":"painful"
}

other_cols = {
    "other_symptoms_fever":"fever",
    "other_symptoms_chills":"chills",
    "other_symptoms_fatigue":"fatigue",
    "other_symptoms_joint_pain":"joint pain",
    "other_symptoms_mouth_sores":"mouth sores",
    "other_symptoms_shortness_of_breath":"shortness of breath"
}


for image in os.listdir(IMAGES_DIR):
    target = f"dataset/images/{image}"
    row = df[(df["image_1_path"] == target) | (df["image_2_path"] == target) | (df["image_3_path"] == target)].iloc[0]
    prompt = f"Patient of {row['age_group']} age and {row['sex_at_birth']} sex at birth presents with a skin condition with onset of {row['condition_duration']}."
    prompt = prompt + f" Condition affects the areas of "

    locations = [location_cols[key] for key in location_cols if row[key] == "YES"]
    prompt += ", ".join(locations) if locations else "unknown location"


    prompt += ". Lesion is described as "

    lesions = [lesion_cols[key] for key in lesion_cols if row[key] == "YES"]
    prompt += ", ".join(lesions) if lesions else "undescribed"


    prompt += ". Patient says they experience "

    symptoms = [other_cols[key] for key in other_cols if row[key] == "YES"]
    prompt += ", ".join(symptoms) if symptoms else "no other symptoms"

    prompt += "."
    prompts.append([image,prompt])

pd.DataFrame(prompts,columns=["image", "text"]).to_csv(os.path.join(PROMPTS_DIR,"scin_prompts.csv"),header=True,index=False)



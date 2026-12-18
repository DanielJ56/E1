import pandas as pd
import os

from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
IMAGES_DIR = os.path.join(DATA_DIR, "images/")

scin_data = os.path.join(SCRIPT_DIR, "scin/scin_data_raw.csv")
pads_data = os.path.join(SCRIPT_DIR, "pads/metadata.csv")
mcr_images = os.path.join(SCRIPT_DIR, "mcrsl/image.xlsx")
mcr_lesions = os.path.join(SCRIPT_DIR, "mcrsl/lesion.xlsx")
mcr_subjects = os.path.join(SCRIPT_DIR,"mcrsl/subject.xlsx")
mcr_diagnosis = os.path.join(SCRIPT_DIR,"mcrsl/unified_diagnosis.xlsx") 

df_mcr_i = pd.read_excel(mcr_images)
df_mcr_l = pd.read_excel(mcr_lesions)
df_mcr_s = pd.read_excel(mcr_subjects)
df_mcr_d = pd.read_excel(mcr_diagnosis)

df_mcr = (df_mcr_i.merge(df_mcr_l[["subject_id","lesion_id","location","diameter"]],on="lesion_id",how="left")
            .merge(df_mcr_s[["subject_id","age","sex","height","weight","skin_reaction_to_sun","moles_body_18","moles_bigger_5mm","moles_bigger_20cm","moles_body","sunburn_age","sunbed","h_cancer","h_skin_cancer","h_skin_cancer_relatives","organ_transplant","immunosuppresion"]],on="subject_id",how="left")
            .merge(df_mcr_d[["lesion_id","unified_diagnosis"]],on="lesion_id",how="left"))
#------AI-----#
df_mcr["image_id"] = df_mcr["image_id"] + ".png"
#----END-----#
df_scin = pd.read_csv(scin_data)
scin_files = set(os.listdir(os.path.join(IMAGES_DIR, "scin")))
names = df_scin[["image_1_path", "image_2_path", "image_3_path"]].apply(lambda c: c.str.split("/").str[-1])
df_scin["image_id"] = names.where(names.isin(scin_files)).bfill(axis=1).iloc[:, 0]
df_scin = df_scin.dropna(subset=["image_id"]) #remove when you have selected cases

df_pads = pd.read_csv(pads_data)


df = pd.DataFrame(columns=["image_id","dataset","diagnosis","sex","age","region","itchy","growing","painful","changed","elevated",
                           "bleeding","cancer_history","skin_cancer_history","h_cancer","h_skin_cancer","h_skin_cancer_relatives","condition_symptoms_darkening","condition_symptoms_burning",
                           "fitzpatrick_skin_type","background_mother","background_father","skin_reaction_to_sun","smoke","sunbed","drink",
                           "pesticide","has_piped_water","has_sewage_system","organ_transplant","immunosuppresion","sunburn_age",
                           "moles_section","moles_body","moles_body_18","moles_bigger_5mm","moles_bigger_20cm",
                           "other_symptoms_section","other_symptoms_fever","other_symptoms_chills","other_symptoms_fatigue",
                           "other_symptoms_joint_pain", "other_symptoms_mouth_sores","other_symptoms_shortness_of_breath",
                           "condition_duration"])

#------AI-----#
PADS_NAMES = {"img_id": "image_id", "diagnostic": "diagnosis", "gender": "sex",
              "itch": "itchy", "grew": "growing", "hurt": "painful", "elevation": "elevated", "bleed": "bleeding",
              "fitspatrick": "fitzpatrick_skin_type"}

MCR_NAMES = {"unified_diagnosis": "diagnosis", "location": "region"}

SCIN_NAMES = {"weighted_skin_condition_label": "diagnosis", "sex_at_birth": "sex", "age_group": "age",
              "condition_symptoms_itching": "itchy", "condition_symptoms_increasing_size": "growing",
              "condition_symptoms_pain": "painful", "textures_raised_or_bumpy": "elevated",
              "condition_symptoms_bleeding": "bleeding"}

body_parts = [c for c in df_scin.columns if c.startswith("body_parts_")]
df_scin["region"] = df_scin[body_parts].apply(
    lambda row: ", ".join(c.removeprefix("body_parts_") for c in body_parts if row[c] == "YES") or None, axis=1)

df = pd.concat([
    df_pads.rename(columns=PADS_NAMES).assign(dataset="pads"),
    df_mcr.rename(columns=MCR_NAMES).assign(dataset="mcrsl"),
    df_scin.rename(columns=SCIN_NAMES).assign(dataset="scin"),
], ignore_index=True).reindex(columns=df.columns)

# Every way of saying "unknown" becomes NaN, except in diagnosis
others = df.columns.drop("diagnosis")
df[others] = df[others].mask(df[others].isin(["UNK", "unknown", "UNKNOWN", "AGE_UNKNOWN", "NONE_IDENTIFIED", "OTHER_OR_UNSPECIFIED"]))

# Yes/no fields
YES_NO = {True: True, False: False, "True": True, "False": False, "Yes": True, "No": False, "YES": True}
YES_NO_COLS = ["itchy", "growing", "painful", "changed", "elevated", "bleeding",
               "condition_symptoms_darkening", "condition_symptoms_burning",
               "cancer_history", "skin_cancer_history", "h_cancer", "h_skin_cancer", "h_skin_cancer_relatives",
               "smoke", "sunbed", "drink", "pesticide", "has_piped_water", "has_sewage_system",
               "organ_transplant", "immunosuppresion", "moles_bigger_5mm", "moles_bigger_20cm",
               "other_symptoms_fever", "other_symptoms_chills", "other_symptoms_fatigue",
               "other_symptoms_joint_pain", "other_symptoms_mouth_sores", "other_symptoms_shortness_of_breath"]
for c in YES_NO_COLS:
    df[c] = df[c].map(YES_NO)

# Sex, region, skin type
df["sex"] = df["sex"].str.lower()
df["region"] = df["region"].str.lower().str.strip().str.replace("_", " ")
df["fitzpatrick_skin_type"] = df["fitzpatrick_skin_type"].astype(str).str.extract(r"([1-6])")[0].astype(float).astype("Int64")

# Age: "AGE_18_TO_29" becomes "18-29", exact ages stay as they are
def clean_age(age):
    if isinstance(age, str):
        return age.removeprefix("AGE_").replace("_TO_", "-")
    return age if pd.isna(age) else int(age)

df["age"] = df["age"].map(clean_age)
#----END-----#

prompts = []
for i, row in df.iterrows():
    string = (
            #------AI-----#
            f"{row['sex'].capitalize() + ' ' if pd.notna(row['sex']) else ''}patient of "
            f"{row['age'] if pd.notna(row['age']) else 'unknown'} age presents with a skin condition"
            f"{' affecting the ' + row['region'] + ' region' if pd.notna(row['region']) else ''}."

            f""" The characteristics that describe the lesion include: {', '.join(
                word for col, word in {
                    'itchy': 'itching', 'growing': 'growing', 'painful': 'painful', 'changed': 'changing',
                    'elevated': 'elevated', 'bleeding': 'bleeding',
                    'condition_symptoms_darkening': 'darkening', 'condition_symptoms_burning': 'burning',
                }.items() if row[col] == True) or 'None available'}."""

            f"{' Lesion onset is ' + row['condition_duration'].replace('_', ' ').lower() + '.' if pd.notna(row['condition_duration']) else ''}"

            f""" Patient cancer history include: {', '.join(
                word for col, word in {
                    'h_cancer': 'patient history of cancer', 'h_skin_cancer': 'patient history of skin cancer',
                    'h_skin_cancer_relatives': 'family history of skin cancer',
                    'cancer_history': 'patient or family history of cancer',
                    'skin_cancer_history': 'patient or family history of skin cancer',
                }.items() if row[col] == True) or 'None available'}."""

            f""" Patient ethnic background or skin type is described as: {', '.join(
                word + str(row[col]).lower() for col, word in {
                    'fitzpatrick_skin_type': 'Fitzpatrick skin type ', 'skin_reaction_to_sun': 'reaction to sun is ',
                }.items() if pd.notna(row[col])) or 'Not Available'}."""

            f""" Patient reports: {', '.join(
                [word for col, word in {
                    'smoke': 'smoking', 'sunbed': 'sunbed use', 'drink': 'drinking', 'pesticide': 'pesticide exposure',
                    'organ_transplant': 'organ transplant', 'immunosuppresion': 'immunosuppression',
                }.items() if row[col] == True]
                + [word for col, word in {
                    'has_piped_water': 'no access to piped water', 'has_sewage_system': 'no access to sewage system',
                }.items() if row[col] == False]
                + (['sunburns at age ' + str(row['sunburn_age'])] if pd.notna(row['sunburn_age']) else [])
                ) or ('No risk factors' if row[[
                    'smoke', 'sunbed', 'drink', 'pesticide', 'organ_transplant', 'immunosuppresion',
                    'has_piped_water', 'has_sewage_system', 'sunburn_age']].notna().any() else 'None available')}."""

            f"{' Patient presents with ' + row['moles_body'].lower() + ' moles on body.' if pd.notna(row['moles_body']) else ''}"
            f"{' Moles greater than 5mm were present.' if row['moles_bigger_5mm'] == True else ''}"
            f"{' Moles greater than 20cm were present.' if row['moles_bigger_20cm'] == True else ''}"

            f"""{' Patient reports ' + text + '.' if (text := ', '.join(
                word for col, word in {
                    'other_symptoms_fever': 'fever', 'other_symptoms_chills': 'chills', 'other_symptoms_fatigue': 'fatigue',
                    'other_symptoms_joint_pain': 'joint pain', 'other_symptoms_mouth_sores': 'mouth sores',
                    'other_symptoms_shortness_of_breath': 'shortness of breath',
                }.items() if row[col] == True)) else ''}"""
            #----END-----#
    )
    #------AI-----#
    prompts.append([row["image_id"], string])

pd.DataFrame(prompts, columns=["image", "text"]).to_csv(os.path.join(DATA_DIR, "prompts", "prompts.csv"), index=False)
#----END-----#

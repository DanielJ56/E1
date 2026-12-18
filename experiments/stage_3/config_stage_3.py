import os
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

IMAGES_DIR = os.path.join(ROOT_DIR, "test_image")
#DATA_DIR = os.path.join(ROOT_DIR, "data/data.csv")
#IMAGES_DIR = os.path.join(ROOT_DIR, "data/images")

PADS_HX_DIR = os.path.join(ROOT_DIR, "data/prompts/pads_prompts.csv")
MCRSL_HX_DIR = os.path.join(ROOT_DIR, "data/prompts/mcrsl_prompts.csv")
SCIN_HX_DIR = os.path.join(ROOT_DIR, "data/prompts/scin_prompts.csv")

TEXT_AGENT_SYSTEM = ("You are a dermatology expert that specializes on analysis of patient history. "
                     "You will be provided with the available history for a dermatology patient. "
                     "Your task is to provide the 3 most likely skin condition based on the "
                     "information available and communicate the single most likely diagnosis, your confidence in that diagnosis , "
                     "and a step by step explanation for your answer, citing evidence from the patient history. ")

TEXT_AGENT_USER = ("Given the following patient history, what skin condition is the best diagnosis? ")

VISION_AGENT_SYSTEM = ("You are a dermatology expert that specializes on analysis of images of skin conditions. "
                       "You will be provided with an image of a skin condition from a patient. "
                        "Your task is to provide the 3 most likely skin conditions based on the "
                        "information available and communicate the single most likely diagnosis, your confidence in that diagnosis , "
                        "and a step by step explanation for your answer. citing evidence from the image. ")

VISION_AGENT_USER = "Given the provided image, what skin condition is the best diagnosis? "

DELIBERATOR_AGENT_SYSTEM = ("You are a dermatology expert that specializes in medical reasoning. "
                            "You will be provided with a report from a visual and a text expert that have "
                            "independently analyzed the patient's images and clinical history respectively. "
                            "Your task is to participate in a discussion forum with other experts on this case and "
                            "contribute your opinion of what the diagnosis should be. The final diagnosis will be "
                            "based on the answers of all participants in the discussion forum. For each round, all "
                            "partcipants will simultaneously read the answers from all other participants from the "
                            "previous roundand be asked to provide a new response. For each round, you will write to the forum"
                            "your answer for the 3 most likely skin conditions, the most likely diagnosis, your confidence "
                            "in that diagnosis, and a step by step explanation for your answer. You will also write your "
                            "thoughts about the discussion and how you came up with your answer in a private field not visible "
                            "to the group.")


DELIBERATOR_AGENT_USER = ("Please consider the following responses from your peers and provide the most likely "
                          "diagnoses, your confidence in that diagnoses, the top 3 most likely diagnoses, and "
                          "your medical explanation for why they are most likely.\n")

model = "claude-opus-4-6"
web_search = "web_search_20260318"




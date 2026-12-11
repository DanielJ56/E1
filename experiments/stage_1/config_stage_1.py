import os
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

IMAGES_DIR = os.path.join(ROOT_DIR, "test_image")
PADS_HX_DIR = os.path.join(ROOT_DIR, "data/prompts/pads_prompts.csv")
MCRSL_HX_DIR = os.path.join(ROOT_DIR, "data/prompts/mcrsl_prompts.csv")
SCIN_HX_DIR = os.path.join(ROOT_DIR, "data/prompts/scin_prompts.csv")

TEXT_AGENT_SYSTEM = "Your task is to provide the most likely dermatology diagnosis given the clinical history and context provided to you"
VISION_AGENT_SYSTEM = "Your task is to provide the most likely dermatology diagnosis given the image provided"
VISION_AGENT_USER = "What skin condition is in this image?"

DELIBERATOR_AGENT_SYSTEM_PRIVATE = "Your task is to provide the most likely dermatology diagnosis. You have been provided a report from a visual agent and a text clinical agent as well as messages from a discussion forum for the case and your private thoughts following each round of discussion. You are writing to your private thoughts."
DELIBERATOR_AGENT_SYSTEM_PUBLIC = "Your task is to provide the most likely dermatology diagnosis. You have been provided a report from a visual agent and a text clinical agent as well as messages from a discussion forum for the case and your private thoughts following each round of discussion. You are writing to the public forum."
DELIBERATOR_AGENT_USER = "Please provide the most likely diagnoses, confidence and your medical explanation for why they are most likely.\n"

model = "claude-opus-5-5"
web_search = "web_search_20260318"




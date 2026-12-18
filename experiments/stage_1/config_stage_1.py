import os
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

IMAGES_DIR = os.path.join(ROOT_DIR, "test_image")
PADS_HX_DIR = os.path.join(ROOT_DIR, "data/prompts/pads_prompts.csv")
MCRSL_HX_DIR = os.path.join(ROOT_DIR, "data/prompts/mcrsl_prompts.csv")
SCIN_HX_DIR = os.path.join(ROOT_DIR, "data/prompts/scin_prompts.csv")

TEXT_AGENT_SYSTEM = "Your task is to provide the most likely dermatology diagnosis given the clinical history and context provided to you"

VISION_AGENT_SYSTEM = "Your task is to provide the most likely dermatology diagnosis given the image provided"
VISION_AGENT_USER = "What skin condition is in this image?"


model = "claude-opus-5-5"
web_search = "web_search_20260318"




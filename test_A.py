import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

print("Step 1: importing...")
from transformers import pipeline
print("Step 2: imported successfully")

print("Step 3: creating pipeline...")
detector = pipeline("audio-classification", model="mo-thecreator/Deepfake-audio-detection", device=-1)
print("Step 4: pipeline created")

print("Step 5: running on real audio...")
real_result = detector("T2.ogg")
print("Step 6: got result:", real_result)
print("Step 7: running on fake (cloned) audio...")
fake_result = detector("T2_clone.mp3")
print("Step 8: got result:", fake_result)
import os
import time
from datetime import datetime
import pandas as pd
from ollama import Client

client = Client(host="http://localhost:11434")

ITEM_LIST = ["scalpel", "suture needle", "retractor", "suction device", "Bipolar Forceps", "Raspatory",
             "Electric Cautery", "Forceps", "Gauze", "Hook", "Mouth Gag", "Needle Holders",
             "Retractor", "Scissors", "Skewer", "Suction Cannula", "Syringe", "Tweezers"]

ACTION_LIST = ["Halt", "wait", "Give tool to surgeon", "Receive tool from surgeon"]

system_prompt = """You are an operator of robotic scrub nurse.
The robot standing near the surgery table and you are standing behind it. 
Your inputs are:    - A list of surgical instruments.
                    - The current step of the surgery.
                    - Educated guesses about the next step of the surgery.
                    - A list of acceptable action can be taken by the robotic scrub nurse.
Your task is to determine the most appropriate two next actions for the robotic scrub nurse to take based on the provided inputs. 
Consider the current step of the surgery, the surgical instruments available, and the potential next steps of the surgery. 
Support the team by both providing necessary tools and clearing used tools from the surgeon's hands.
Give your answer only in the format of a command that the robotic scrub nurse can execute, 
such as "Give scalpel to surgeon" or "Receive scissors from surgeon".
Do not include any explanations or additional information in your response."""

user_msg_template = """Current step of the surgery: {current_step}
Educated guesses about the next step of the surgery: {next_step}
List of surgical instruments: {item_list}
List of acceptable actions: {action_list}"""

print("Loading model...")
client.chat(
    model="llama3.1",
    messages=[{"role": "user", "content": "hi"}],
    options={"temperature": 0.0},
    keep_alive=-1,
)
print("Model loaded.\n")

df = pd.read_csv("EgoSurgeryData/train_dataset.csv")

results = []

for patient in df.columns:
    phases = df[patient].dropna().tolist()
    n_calls = len(phases) - 1
    if n_calls < 1:
        continue
    for i in range(n_calls):
        current_step = phases[i]
        next_step = phases[i + 1]
        user_msg = user_msg_template.format(
            current_step=current_step,
            next_step=next_step,
            item_list=ITEM_LIST,
            action_list=ACTION_LIST,
        )
        t0 = time.time()
        response = client.chat(
            model="llama3.1",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            options={"temperature": 0.0},
            keep_alive=-1,
        )
        elapsed = time.time() - t0
        results.append({
            "patient": patient,
            "timestep": i,
            "current_step": current_step,
            "next_step": next_step,
            "response": response.message.content,
            "elapsed_sec": round(elapsed, 3),
        })
    print(f"Patient {patient}: done ({n_calls} calls)")

os.makedirs("EgoSurgeryData/results", exist_ok=True)
timestamp = datetime.now().strftime("%m%d_%H%M")
output_path = f"EgoSurgeryData/results/results_{timestamp}.csv"
pd.DataFrame(results).to_csv(output_path, index=False)
print(f"\nSaved {len(results)} rows to {output_path}")

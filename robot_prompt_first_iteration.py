from ollama import Client
import os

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

user_msg = """Current step of the surgery: {current_step}
Educated guesses about the next step of the surgery: {next_step}
List of surgical instruments: {item_list}
List of acceptable actions: {action_list}"""

user_msg = user_msg.format(current_step="hemostasis", next_step="dissection", item_list=ITEM_LIST, action_list=ACTION_LIST)

response = client.chat(model="llama3.1", messages=[
        {"role": "system", "content": system_prompt },
        {"role": "user", "content": user_msg }
        ],
        options={"temperature": 0.0},
        )
print(response.message.content)
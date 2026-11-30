python -m pip install transformers torch

from transformers import pipeline
bot = pipeline("text-generation", model="gpt2")
print("Chatbot: Hello!")
while True:
    msg = input("You: ")
    if msg == "exit": break
    print(bot(msg, max_new_tokens=20)[0]['generated_text'])
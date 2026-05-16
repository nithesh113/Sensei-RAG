import ollama

from app.prompts.jlpt_prompt import SYSTEM_PROMPT


MODEL_NAME = "qwen2.5:7b"



def generate_quiz(context: str):
    response = ollama.chat(
        model=MODEL_NAME,
        format="json",
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": context
            }
        ],
        options={
            "temperature": 0.0,  # CRITICAL: 0.0 forces the model to be literal and not "creative"
            "top_p": 0.1,
            "repeat_penalty": 1.1,
            "num_ctx": 2048
        }
    )

    return response["message"]["content"].strip()
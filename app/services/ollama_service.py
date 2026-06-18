import ollama

MODEL_NAME = "gemma3:4b"


def generate_quiz(system_prompt: str, context: str) -> str:
    """Send a chat completion to the local Ollama model and return its raw text.

    Temperature/top_p biases are tuned for literal JSON compliance.
    """
    response = ollama.chat(
        model=MODEL_NAME,
        format="json",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context},
        ],
        options={
            "temperature": 0.0,   # 0.0 -> literal predictability
            "top_p": 0.1,
            "repeat_penalty": 1.1,
            "num_ctx": 2048,
        },
    )
    return response["message"]["content"].strip()

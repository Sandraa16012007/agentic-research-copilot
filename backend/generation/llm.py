import ollama

def generate_answer(prompt):
    response = ollama.chat(model='mistral',
        messages = [{'role': 'user', 'content': prompt}],
    )
    return response['message']['content']
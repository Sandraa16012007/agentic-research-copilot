def build_prompt(question, retrieved_chunks):
    context = ""
    for chunk in retrieved_chunks:
        context += chunk["text"]
        
    prompt = f"""
        You are a helpful research assistant.

        Answer ONLY using the provided context.

        If the answer is not contained in the context,
        say:
        "I could not find that information."

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
        
    return prompt
"""Write a structured lesson at the requested difficulty."""

def write_lesson(client, topic: str, level: str = "beginner") -> str:
    prompt = (f"Write a {level} lesson about {topic}. Include a clear explanation, "
              "two worked examples, and a short summary. Be accurate and concise.")
    return client.complete(prompt)


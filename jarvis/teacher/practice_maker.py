"""Create practice questions from lesson material."""

def make_practice(client, lesson: str, count: int = 5) -> str:
    return client.complete(f"Create {count} varied questions and worked answers based only on this lesson:\n{lesson}")


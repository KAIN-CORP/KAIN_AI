"""Mock email and calendar actions; no messages are sent."""

def draft_email(to: str, subject: str, body: str) -> dict[str, str]:
    return {"status": "mock_draft", "to": to, "subject": subject, "body": body}


def create_event(title: str, start: str) -> dict[str, str]:
    return {"status": "mock_event", "title": title, "start": start}


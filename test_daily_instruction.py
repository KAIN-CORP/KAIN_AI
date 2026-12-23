from word_tools import transform
from daily_instruction import questions


def test_numeric_comparison():
    assert transform("Which number is smaller: -2.21 or -2.20?")=="-2.21"
    assert transform("What is bigger, 9007199254740993 vs 9007199254740992?")=="9007199254740993"
    assert transform("Which is greater, 0.5 and .50?")=="Both numbers are equal."
    assert transform("Which is larger, 2 kg or 3 g?") is None
    assert transform("Which is larger, 12 or 43? Reply with the number.")=="43"


def test_word_tools():
    assert transform("Repeat exactly: Teal   café!")=="Teal   café!"
    assert transform("Reverse the word order: Hello two worlds now")=="now worlds two Hello"
    assert transform("Return only the first word: Monday morning")=="Monday"
    assert transform("Return only the last word: Monday morning")=="morning"
    assert transform("How do I repeat exactly: Hello?") is None
    assert transform("Repeat exactly:   ") is None


def test_daily_is_disjoint(tmp_path,monkeypatch):
    import json
    import daily_instruction
    monkeypatch.setattr(daily_instruction,"DATA",tmp_path)
    for number in range(3,7):
        folder=tmp_path/f"instruction_round{number}"
        folder.mkdir()
        (folder/"tutor.json").write_text(json.dumps({"practice":dict.fromkeys(daily_instruction.NAMES,10)}))
    class Bytes:
        def encode(self,text):
            return list(text.encode())
    first=questions(Bytes(),"2026-12-22",set())
    seen={row["prompt"] for row in first}
    second=questions(Bytes(),"2026-12-23",seen)
    assert len(seen)==len(second)==100
    assert seen.isdisjoint({row["prompt"] for row in second})

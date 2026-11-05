"""Tiny examples of the request, tool-call, result, answer protocol."""

def examples() -> list[str]:
    return [
        "<|user|>What is 2 plus 3?<|end|><|assistant|><|tool_call|>{\"name\":\"calculator\",\"arguments\":{\"expression\":\"2+3\"}}<|end|><|tool_result|>5<|end|><|assistant|>2 plus 3 is 5.<|end|>",
        "<|user|>What is the lamp status?<|end|><|assistant|><|tool_call|>{\"name\":\"device_status\",\"arguments\":{\"device\":\"lamp\"}}<|end|><|tool_result|>{\"state\":\"off\"}<|end|><|assistant|>The lamp is off.<|end|>",
    ]


"""Safe discovery reports declared mock devices only."""

def discover(registry) -> list[dict[str, str]]:
    return [{"device": item["device"], "connector": item["connector"], "status": "declared_mock"}
            for item in registry.list_devices() if "device" in item and "connector" in item]


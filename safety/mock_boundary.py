"""Central boundary keeping peripheral access MOCK-only in this phase."""

MOCK_ONLY = True


def block_real_device_access(feature: str) -> bool:
    """Print a mock notice and stop callers before device I/O."""
    if MOCK_ONLY:
        print(f"[MOCK] {feature} is disabled; no real device or sensor was opened.")
        return True
    return False

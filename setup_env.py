"""Compatibility entry point for the retired Google Custom Search setup."""

from __future__ import annotations


def main() -> None:
    print(
        "KAIN no longer uses Google Custom Search credentials. "
        "Tutor Bridge searches through DuckDuckGo and reads optional settings "
        "from a .env file. See tutor_bridge.py's module documentation."
    )


if __name__ == "__main__":
    main()

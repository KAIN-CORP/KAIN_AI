"""Human-only driver activation. Run from a terminal and type the exact confirmation."""

import json
from pathlib import Path
import sys


def approve(draft: Path, drivers_dir: Path, input_fn=input) -> Path:
    profile = json.loads(draft.read_text(encoding="utf-8"))
    if profile.get("active") is not False or profile.get("permission_level") != 3:
        raise ValueError("Only an inactive level-3 draft can be reviewed here.")
    answer = input_fn(f"Review device {profile['device']} and its actions. Type ACTIVATE {profile['device']} to approve: ").strip()
    if answer != f"ACTIVATE {profile['device']}":
        raise PermissionError("Human approval was not given; the draft remains inactive.")
    profile["active"] = True
    drivers_dir.mkdir(parents=True, exist_ok=True)
    target = drivers_dir / draft.name
    if target.exists():
        raise FileExistsError("A driver with that name already exists; review and merge it manually.")
    target.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return target


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: py -m driver_generator.approve <draft.yaml> <drivers-folder>")
    try:
        print(f"Approved profile saved to {approve(Path(sys.argv[1]), Path(sys.argv[2]))}")
    except (OSError, ValueError, PermissionError) as exc:
        print(f"Approval stopped: {exc}")
        raise SystemExit(1)

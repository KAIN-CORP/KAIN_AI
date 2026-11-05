"""Small role wrappers that propose work but never bypass tool permissions."""

from dataclasses import dataclass


@dataclass
class Agent:
    name: str
    description: str
    permission_level: int = 0

    def propose(self, goal: str) -> dict[str, str]:
        return {"agent": self.name, "goal": goal[:500], "status": "proposal_only"}


PLANNER = Agent("planner", "Break a goal into steps")
CODER = Agent("coder", "Suggest code changes for human review")
RESEARCHER = Agent("researcher", "Gather information through approved tools")
CONTROLLER = Agent("controller", "Propose device operations behind safety checks")
VERIFIER = Agent("verifier", "Check output against a fixed requirement")


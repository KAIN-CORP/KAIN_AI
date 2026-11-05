# Safety model

The safety gate is ordinary Python code called by the tool and connector execution paths. Prompts cannot bypass it. Unknown devices and the categories `unknown`, `car`, `medical`, and `power_system` are level 3: explicit human approval plus physical-presence indication. Level 0 allows read/status actions only. Level 2 requires a confirmation callback. The gate checks kill-switch state and action-rate limits and records authorization or denial to append-only JSON Lines.

Every device profile lists allowed actions and numeric ranges. A connector defaults to mock mode and requires an explicit call with `dry_run=False` before its real path is used. Only HTTPS is supported by the sample real HTTP connector. Bluetooth, USB serial, GPIO, MQTT, CAN, and screen-control implementations are placeholders that fail closed until hardware-specific code and review exist.

The file tool resolves paths under the project workspace and refuses writes into `safety/`. The code runner accepts a small AST allow-list, runs in a child process, and enforces a time limit. Driver drafts are inactive and activation requires the human-run approval script. The software kill switch is not a substitute for a physical emergency stop; the hardware E-stop adapter defaults to active when no input is configured.


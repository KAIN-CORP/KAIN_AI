"""Optional Streamlit status dashboard; no control action is wired to hardware."""

from pathlib import Path
import json


def main() -> None:
    try:
        import streamlit as st
    except ImportError:
        print("Dashboard needs the optional packages: py -m pip install -r requirements-dashboard.txt")
        return
    st.set_page_config(page_title="KAIN_AI status", layout="wide")
    st.title("KAIN_AI status")
    st.info("Mock mode is active. This page does not send commands to devices.")
    stop_path = Path("data/STOP")
    stopped = stop_path.exists() and stop_path.read_text(encoding="utf-8").strip().lower() != "off"
    st.metric("Stop switch", "STOPPED" if stopped else "Ready")
    reports = Path("reports")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Latest training loss")
        log = reports / "train_log.csv"
        if log.exists():
            import csv
            with log.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))[-500:]
            if rows:
                st.line_chart({"training": [float(row["train_loss"]) for row in rows],
                               "validation": [float(row["val_loss"]) for row in rows]}, x_label="steps")
        else:
            st.write("No training log yet.")
    with col2:
        st.subheader("Latest teaching round")
        rounds = sorted(reports.glob("round_*.json")) if reports.exists() else []
        st.json(json.loads(rounds[-1].read_text(encoding="utf-8")) if rounds else {"status": "No rounds yet"})
    st.subheader("Declared mock devices")
    try:
        from device_registry.registry import DeviceRegistry
        from device_registry.discovery import discover
        st.json(discover(DeviceRegistry(Path("drivers"))))
    except Exception:
        st.write("Device list is unavailable.")
    st.subheader("Recent audit records")
    audit = reports / "audit.jsonl"
    if audit.exists():
        try:
            st.json([json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()[-20:]])
        except json.JSONDecodeError:
            st.write("The audit file contains an unreadable line.")
    curriculum = Path("data/lessons/curriculum.json")
    if curriculum.exists():
        st.subheader("Teaching progress")
        st.dataframe(json.loads(curriculum.read_text(encoding="utf-8")), use_container_width=True)
    if st.button("STOP", type="primary"):
        stop_path.parent.mkdir(parents=True, exist_ok=True)
        stop_path.write_text("STOP\n", encoding="utf-8")
        st.error("Stop flag saved. Device control is not connected in this dashboard.")


if __name__ == "__main__":
    main()

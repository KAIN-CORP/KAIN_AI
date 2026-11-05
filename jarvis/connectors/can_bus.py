from connectors.base_connector import BaseConnector


class CanBusConnector(BaseConnector):
    name = "can_bus"

    def _send_real(self, device: str, action: str, parameters: dict) -> dict:
        raise RuntimeError("CAN bus needs a human-reviewed vehicle or equipment profile. Use mock mode.")


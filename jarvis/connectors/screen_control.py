from connectors.base_connector import BaseConnector


class ScreenControlConnector(BaseConnector):
    name = "screen_control"

    def _send_real(self, device: str, action: str, parameters: dict) -> dict:
        raise RuntimeError("Screen automation is not configured. Use mock mode.")


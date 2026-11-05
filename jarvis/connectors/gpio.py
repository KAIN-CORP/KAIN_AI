from connectors.base_connector import BaseConnector


class GpioConnector(BaseConnector):
    name = "gpio"

    def _send_real(self, device: str, action: str, parameters: dict) -> dict:
        raise RuntimeError("GPIO support needs a configured pin map and board. Use mock mode.")


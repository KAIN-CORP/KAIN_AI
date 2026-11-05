from connectors.base_connector import BaseConnector


class BluetoothConnector(BaseConnector):
    name = "bluetooth"

    def _send_real(self, device: str, action: str, parameters: dict) -> dict:
        raise RuntimeError("Bluetooth hardware support is not configured. Use mock mode.")


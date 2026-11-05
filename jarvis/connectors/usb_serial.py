from connectors.base_connector import BaseConnector


class UsbSerialConnector(BaseConnector):
    name = "usb_serial"

    def _send_real(self, device: str, action: str, parameters: dict) -> dict:
        raise RuntimeError("USB/serial hardware support is not configured. Use mock mode.")


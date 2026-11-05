from connectors.base_connector import BaseConnector


class MqttConnector(BaseConnector):
    name = "mqtt"

    def _send_real(self, device: str, action: str, parameters: dict) -> dict:
        raise RuntimeError("MQTT broker support is not configured. Use mock mode.")


"""HTTP connector. Real requests require an explicit URL and stay read/send bounded."""

from urllib.request import Request, urlopen
import json

from connectors.base_connector import BaseConnector


class WifiHttpConnector(BaseConnector):
    name = "wifi_http"

    def __init__(self, gate, mock: bool = True, base_url: str = "") -> None:
        super().__init__(gate, mock)
        self.base_url = base_url.rstrip("/")

    def _send_real(self, device: str, action: str, parameters: dict) -> dict:
        if not self.base_url.startswith("https://"):
            raise ValueError("Real HTTP device connections require an HTTPS base URL.")
        request = Request(self.base_url + "/" + device, data=json.dumps({"action": action, "parameters": parameters}).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=3) as response:
            return {"status": response.status, "body": response.read(2048).decode("utf-8", errors="replace")}


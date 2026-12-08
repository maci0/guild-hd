"""Minimal client for a local ComfyUI server's HTTP API (stdlib only).

Used by qwen_edit.py and props3d.py. The server is started separately
(`python main.py --listen 127.0.0.1 --port 8188`); see docs/regen.md.
"""

import json
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

POLL_S = 0.5
TIMEOUT_S = 3600.0  # one image; a wedged server must fail the run, not hang it


class Comfy:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        self.client_id = uuid.uuid4().hex

    def _get(self, path: str) -> bytes:
        with urllib.request.urlopen(f"{self.url}{path}", timeout=60) as r:
            data: bytes = r.read()
            return data

    def upload(self, png: Path) -> str:
        """Upload into the server's input dir; returns the name LoadImage takes."""
        boundary = uuid.uuid4().hex
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{png.name}"\r\n'
                "Content-Type: image/png\r\n\r\n"
            ).encode()
            + png.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        req = urllib.request.Request(
            f"{self.url}/upload/image", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            name: str = json.load(r)["name"]
            return name

    def run(self, graph: dict[str, dict[str, object]], output_node: str, output_key: str = "images") -> bytes:
        """Queue graph, wait for it, return the first file output_node saved under output_key."""
        return self.run_many(graph, [output_node], output_key)[output_node]

    def run_many(
        self, graph: dict[str, dict[str, object]], output_nodes: list[str], output_key: str = "images"
    ) -> dict[str, bytes]:
        """Queue graph, wait for it, return the first file each of output_nodes saved under output_key."""
        req = urllib.request.Request(
            f"{self.url}/prompt",
            data=json.dumps({"prompt": graph, "client_id": self.client_id}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            prompt_id = json.load(r)["prompt_id"]
        deadline = time.monotonic() + TIMEOUT_S
        while time.monotonic() < deadline:
            hist = json.loads(self._get(f"/history/{prompt_id}"))
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI error: {json.dumps(status.get('messages', []))[:2000]}")
                out = {}
                for node in output_nodes:
                    files = entry.get("outputs", {}).get(node, {}).get(output_key, [])
                    if not files:
                        raise RuntimeError(f"node {node} produced no {output_key}")
                    q = urllib.parse.urlencode({k: files[0][k] for k in ("filename", "subfolder", "type")})
                    out[node] = self._get(f"/view?{q}")
                return out
            time.sleep(POLL_S)
        raise TimeoutError(f"prompt {prompt_id} did not finish in {TIMEOUT_S}s")


def upscale_graph(image_name: str, model: str) -> dict[str, dict[str, object]]:
    """x4 (the model's own factor) of an uploaded image; node "out" is a PreviewImage, so the
    result goes to the server's temp dir (cleared at server start), not its output dir."""
    return {
        "model": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model}},
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "up": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["model", 0], "image": ["img", 0]}},
        "out": {"class_type": "PreviewImage", "inputs": {"images": ["up", 0]}},
    }

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMClient:
    def __init__(
        self,
        base_url="http://localhost:1234",
        model="google/gemma-4-e2b",
        timeout=300,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, prompt, system_prompt=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")
        if system_prompt is not None and (
            not isinstance(system_prompt, str) or not system_prompt.strip()
        ):
            raise ValueError("system_prompt must be a non-empty string.")

        payload = {
            "model": self.model,
            "system_prompt": system_prompt or "",
            "input": prompt,
        }
        request = Request(
            f"{self.base_url}/api/v1/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"LM Studio request failed with status {error.code}: {detail}"
            ) from error
        except TimeoutError as error:
            raise RuntimeError(
                f"Timed out waiting for LM Studio after {self.timeout} seconds. "
                "Check that the model is responding, then retry."
            ) from error
        except URLError as error:
            raise RuntimeError(
                "Unable to connect to LM Studio. Confirm it is running at "
                f"{self.base_url}."
            ) from error

        output = data.get("output", [])
        messages = [
            item.get("content", "").strip()
            for item in output
            if item.get("type") == "message" and isinstance(item.get("content"), str)
        ]
        if not messages:
            raise RuntimeError("LM Studio returned no assistant message.")
        return " ".join(messages).strip()

    def generate_response(self, prompt, system_prompt=None):
        return self.generate(prompt, system_prompt)
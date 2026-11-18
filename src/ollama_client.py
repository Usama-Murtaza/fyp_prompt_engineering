"""The only part of the project that talks to the language models (proposal 2.5.1, model execution layer).

Every query is sent in Ollama raw mode (decision 8), with the context window, token limit,
temperature and seed set explicitly. All timings and token counts are copied from
Ollama's own response metadata; nothing is estimated.

Ollama reports durations in NANOSECONDS (1 second = 1,000,000,000 ns):
  total_duration       whole request, including loading the model if it was not in memory
  load_duration        time spent loading the model
  prompt_eval_duration time spent reading the prompt
  eval_duration        time spent generating the answer
  prompt_eval_count    number of prompt tokens processed
  eval_count           number of tokens generated
  done_reason          "stop" = finished naturally, "length" = cut off at num_predict
"""
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NS_PER_SECOND = 1_000_000_000


def ns_to_s(value):
    """Convert Ollama nanoseconds to seconds; keep None if the field was missing."""
    return None if value is None else value / NS_PER_SECOND


def load_model_config(path: Path = PROJECT_ROOT / "config" / "model_config.yaml") -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@dataclass
class GenerationResult:
    ok: bool
    model_requested: str
    model_reported: str = None
    response_text: str = None
    done_reason: str = None
    prompt_tokens: int = None
    generated_tokens: int = None
    total_duration_s: float = None
    load_duration_s: float = None
    prompt_eval_duration_s: float = None
    eval_duration_s: float = None
    wall_clock_s: float = None
    attempts: int = 0
    error_status: str = "ok"
    timestamp_utc: str = None
    options_sent: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class OllamaClient:
    """Send one raw-mode prompt to Ollama and return a GenerationResult.

    `session` and `sleep` can be replaced in tests, so error handling can be checked
    without a GPU or a running Ollama server.
    """

    def __init__(self, config: dict = None, session=None, sleep=time.sleep):
        self.config = config or load_model_config()
        self.url = self.config["ollama_url"].rstrip("/") + "/api/generate"
        self.session = session or requests.Session()
        self.sleep = sleep
        req = self.config["request"]
        self.timeout = req["timeout_seconds"]
        self.max_retries = req["max_retries"]
        self.backoff = req["backoff_seconds"]
        self.keep_alive = req["keep_alive"]
        self.num_ctx = self.config["generation"]["num_ctx"]

    def build_payload(self, raw_prompt, model_tag, temperature, seed, num_predict) -> dict:
        return {
            "model": model_tag,
            "prompt": raw_prompt,
            "raw": True,               # decision 8: no model-specific template
            "stream": False,           # one complete JSON answer
            "keep_alive": self.keep_alive,
            "options": {               # top_p deliberately absent -> runtime default
                "temperature": float(temperature),
                "seed": int(seed),
                "num_ctx": int(self.num_ctx),
                "num_predict": int(num_predict),
            },
        }

    def generate(self, raw_prompt, model_tag, temperature, seed, num_predict) -> GenerationResult:
        payload = self.build_payload(raw_prompt, model_tag, temperature, seed, num_predict)
        result = GenerationResult(ok=False, model_requested=model_tag, options_sent=payload["options"])
        total_attempts = 1 + self.max_retries

        for attempt in range(1, total_attempts + 1):
            result.attempts = attempt
            result.timestamp_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
            start = time.perf_counter()
            try:
                resp = self.session.post(self.url, json=payload, timeout=self.timeout)
                result.wall_clock_s = time.perf_counter() - start
            except requests.Timeout:
                result.error_status = "timeout"
            except requests.ConnectionError:
                result.error_status = "connection_error"
            else:
                if resp.status_code >= 500:
                    result.error_status = f"http_{resp.status_code}"          # server problem: retry
                elif resp.status_code != 200:
                    result.error_status = f"http_{resp.status_code}"          # our request is wrong: do not retry
                    return result
                else:
                    return self._parse(resp, result)

            if attempt < total_attempts:
                self.sleep(self.backoff[min(attempt - 1, len(self.backoff) - 1)])
        return result

    @staticmethod
    def _parse(resp, result: GenerationResult) -> GenerationResult:
        try:
            data = resp.json()
        except ValueError:
            result.error_status = "bad_json"
            return result
        result.model_reported = data.get("model")
        result.response_text = data.get("response")
        result.done_reason = data.get("done_reason")
        result.prompt_tokens = data.get("prompt_eval_count")
        result.generated_tokens = data.get("eval_count")
        result.total_duration_s = ns_to_s(data.get("total_duration"))
        result.load_duration_s = ns_to_s(data.get("load_duration"))
        result.prompt_eval_duration_s = ns_to_s(data.get("prompt_eval_duration"))
        result.eval_duration_s = ns_to_s(data.get("eval_duration"))
        if result.response_text is None or not data.get("done", False):
            result.error_status = "incomplete_response"
        elif result.model_reported != result.model_requested:
            result.error_status = "model_mismatch"
        else:
            result.ok = True
            result.error_status = "ok"
        return result

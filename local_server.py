"""Scoped loopback llama.cpp inference for the quantized CPU pilot."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


class LlamaBackend:
    def __init__(self, url, model):
        self.url = url
        self.model = model

    def generate(self, messages, max_new_tokens):
        payload = dict(messages=messages, model=self.model, temperature=0, seed=42,
                       max_tokens=max_new_tokens, cache_prompt=False)
        req = Request(self.url + "/v1/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type":"application/json"})
        start = time.perf_counter()
        with urlopen(req, timeout=600) as res:
            response = json.load(res)
        elapsed = time.perf_counter() - start
        choice = response["choices"][0]
        if choice["finish_reason"] not in ("stop", "length"):
            raise RuntimeError(f"Unexpected backend stop: {choice['finish_reason']}")
        return dict(text=choice["message"]["content"], tokens=response["usage"]["completion_tokens"],
                    prompt_tokens=response["usage"]["prompt_tokens"], latency_s=elapsed,
                    cap_hit=choice["finish_reason"] == "length", stop_reason=choice["finish_reason"])


@contextmanager
def serve(executable, weights, alias):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [str(Path(executable).resolve()), "-m", str(Path(weights).resolve()), "--alias", alias,
           "--host","127.0.0.1","--port",str(port),"-c","8192","-np","1","-ngl","0","-t","4","--no-warmup"]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-1500:])
                try:
                    with urlopen(url + "/v1/models", timeout=2) as res:
                        if alias in [r["id"] for r in json.load(res)["data"]]:
                            break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("Local inference server did not become ready")
            yield LlamaBackend(url, alias)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

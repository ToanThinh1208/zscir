"""Optional local Qwen2.5-VL-7B CPU check. This does not run or score a dataset."""

from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zscir.check import probe
from zscir.common import PROJECT, file_hash, read, save
from zscir.models import Models
from zscir.schema import parse_caption

REPO = "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF"
REVISION = "508edd0afaa66bb9e9f40587acc2184f02daf1f6"
WEIGHTS = {
    "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf": "9258bf05b12686d097ff3b6b18d968ab393649780aa2b3cd67fec43d50554392",
    "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf": "2ddb555391bae966e412deab9e07b58afa18bcc06930ba0f1c78a3695ab9e506",
}


def request(port, path, payload=None, key=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=420)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request(
                "POST",
                path,
                body=json.dumps(payload),
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            )
        response = conn.getresponse()
        content = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(str(content)[:500])
        return content
    finally:
        conn.close()


@contextmanager
def local_server(binary, folder, out, threads):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    lm, vision = [str(folder / name) for name in WEIGHTS]
    command = [
        str(binary.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
        "-m",
        lm,
        "--mmproj",
        vision,
        "--no-mmproj-offload",
        "-ngl",
        "0",
        "--parallel",
        "1",
        "--threads",
        str(threads),
        "-c",
        "4096",
        "--image-max-tokens",
        "128",
        "--no-warmup",
        "--jinja",
    ]
    with out.with_suffix(".log").open("w") as stream:
        key = secrets.token_hex(24)
        proc = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ, LLAMA_API_KEY=key)
        )
        try:
            start = time.monotonic()
            while True:
                if proc.poll() is not None or time.monotonic() - start > 180:
                    raise RuntimeError("llama-server startup failed. See the .log file.")
                try:
                    if request(port, "/health").get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    time.sleep(1)
            yield port, key
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def multimodal(messages, images):
    it = iter(images)
    for block in messages[1]["content"]:
        if block["type"] == "image":
            buf = io.BytesIO()
            next(it).save(buf, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            block.update(type="image_url", image_url={"url": url})
    return messages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, type=Path, help="llama-server executable")
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--photo", type=Path, help="Optional local image for an extra caption test")
    p.add_argument("--out", default=Path("zscir_runs/gguf_check.json"), type=Path)
    p.add_argument("--threads", default=2, type=int)
    args = p.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    log = dict(
        model=REPO,
        revision=REVISION,
        weights=WEIGHTS,
        backend="llama.cpp CPU",
        response_format="json_object",
        benchmark=False,
        ok=False,
        requests=[],
    )
    config = read(PROJECT / "config/default.json")["model"]
    adapter = Models(config, read(PROJECT / "config/prompts.json"))
    try:
        for name, expected in WEIGHTS.items():
            if file_hash(args.weights / name) != expected:
                raise ValueError(f"Checkpoint checksum mismatch for {name}")
        with local_server(args.server, args.weights, args.out, args.threads) as (port, key):

            def generate(task, images, **fields):
                print(task, len(images), flush=True)
                messages = multimodal(adapter._messages(task, images, fields), images)
                result = request(
                    port,
                    "/v1/chat/completions",
                    dict(
                        model="local",
                        messages=messages,
                        response_format={"type": "json_object"},
                        temperature=0,
                        seed=17,
                        max_tokens=config["max_new_tokens"],
                    ),
                    key=key,
                )
                answer = result["choices"][0]["message"]["content"]
                log["requests"].append(
                    dict(task=task, images=len(images), usage=result.get("usage"), text=answer)
                )
                save(args.out, log)
                return answer

            if args.photo:
                with Image.open(args.photo) as im:
                    log["photo_sha256"] = file_hash(args.photo)
                    log["caption"] = parse_caption(generate("caption", [im.convert("RGB")]))
            probe(generate, log)
            log["ok"] = True
    except Exception as exc:
        log["error"] = type(exc).__name__
        raise
    finally:
        save(args.out, log)
    print(args.out)


if __name__ == "__main__":
    main()

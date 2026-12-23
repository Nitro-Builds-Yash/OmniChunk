"""Start Cleave server and expose it via ngrok."""

import contextlib
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def kill_port(port: int):
    """Kill whatever is listening on the given port (Windows)."""
    try:
        result = subprocess.run(
            ["netstat", "-ano"],
            capture_output=True,
            text=True,
        )
        for line in result.stdout.splitlines():
            if f":{port}" in line and "LISTENING" in line:
                pid = line.strip().split()[-1]
                print(f"  Killing PID {pid} on port {port}...")
                subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True)
    except Exception as e:
        print(f"  Warning: {e}")


def main():
    port = 8321
    # Lives in scripts/; uvicorn imports `cleave.app` relative to the repo root.
    os.chdir(Path(__file__).resolve().parent.parent)

    # The secrets normally live in .env (see .env.example); load it before
    # checking, without overriding anything already set in the environment.
    try:
        from dotenv import load_dotenv

        load_dotenv(".env", override=False)
    except ImportError:
        pass

    # A public tunnel without auth hands anyone with the URL your uploads and
    # your LLM quota. Refuse to start unless both secrets are set.
    missing = [v for v in ("NGROK_AUTHTOKEN", "CLEAVE_API_KEY") if not os.environ.get(v)]
    if missing:
        print(
            f"ERROR: set {', '.join(missing)} (in .env or the environment) before exposing Cleave publicly."
        )
        return

    # 1. Free the port if occupied
    if is_port_in_use(port):
        print(f"Port {port} is in use, freeing it...")
        kill_port(port)
        time.sleep(2)

    # 2. Start the FastAPI server in a new window
    print(f"Starting Cleave server on port {port}...")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "cleave.app:app",
            "--host",
            "127.0.0.1",  # ngrok tunnels to loopback; no need to listen on the LAN
            "--port",
            str(port),
        ],
        creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
    )

    # 3. Wait for server to be ready
    print("Waiting for server to start...")
    for _ in range(15):
        if is_port_in_use(port):
            break
        time.sleep(1)
    else:
        print("ERROR: Server failed to start!")
        server.kill()
        return

    print(f"Server is running on http://localhost:{port}")

    # 4. Connect ngrok
    try:
        try:
            from pyngrok import conf, ngrok
        except ImportError:
            raise RuntimeError("pyngrok is not installed; run `uv sync --extra ngrok`") from None

        pyngrok_config = conf.get_default()
        pyngrok_config.auth_token = os.environ["NGROK_AUTHTOKEN"]

        print(f"Starting ngrok tunnel to port {port}...")
        tunnel = ngrok.connect(port)
        print(f"\n{'=' * 50}")
        print(f"  ngrok public URL: {tunnel.public_url}")
        print(f"{'=' * 50}\n")
        input("Press Enter to stop everything...\n")
    except Exception as e:
        print(f"ngrok error: {e}")
        input("Press Enter to stop the server...\n")
    finally:
        # Cleanup
        print("Shutting down...")
        with contextlib.suppress(Exception):
            ngrok.kill()
        server.kill()
        print("Done.")


if __name__ == "__main__":
    main()

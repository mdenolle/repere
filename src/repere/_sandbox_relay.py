"""Runs inside a sandbox that has filtered internet: relays 127.0.0.1:PORT to the proxy's
Unix socket, runs the agent's command, and exits with its status.

    python _sandbox_relay.py SOCKET PORT -- command ...

Standard library only (it runs with the sandbox's own Python).
"""
import os
import socket
import subprocess
import sys
import threading


def _pipe(a: socket.socket, b: socket.socket) -> None:
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def _serve(listener: socket.socket, sock_path: str) -> None:
    while True:
        try:
            client, _ = listener.accept()
        except OSError:
            return
        up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            up.connect(sock_path)
        except OSError:
            client.close()
            continue
        threading.Thread(target=_pipe, args=(client, up), daemon=True).start()
        threading.Thread(target=_pipe, args=(up, client), daemon=True).start()


def main() -> int:
    sock_path, port = sys.argv[1], int(sys.argv[2])
    cmd = sys.argv[sys.argv.index("--") + 1:]
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", port))
        listener.listen(64)
        threading.Thread(target=_serve, args=(listener, sock_path), daemon=True).start()
    except OSError:  # a relay of an earlier command in this sandbox still holds the port
        pass
    return subprocess.call(cmd, env=os.environ)


if __name__ == "__main__":
    sys.exit(main())

import contextlib
import http.client
import socket
import threading
import time


@contextlib.contextmanager
def exchange(port, method, path, deadline, body=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"{method} {path} deadline expired")
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=remaining)
    try:
        connection.connect()
        sock = connection.sock
        expired = threading.Event()

        def expire():
            expired.set()
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

        timer = threading.Timer(max(0, deadline - time.monotonic()), expire)
        timer.daemon = True
        timer.start()
        try:
            headers = {"Content-Type": "application/json"} if body is not None else {}
            connection.request(method, path, body, headers)
            with connection.getresponse() as response:
                yield response
        except (OSError, http.client.HTTPException) as error:
            if expired.is_set() or time.monotonic() >= deadline:
                raise TimeoutError(f"{method} {path} deadline expired") from error
            raise
        finally:
            timer.cancel()
            timer.join()
        if expired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError(f"{method} {path} deadline expired")
    finally:
        connection.close()

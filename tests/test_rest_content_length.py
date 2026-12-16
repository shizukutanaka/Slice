"""Regression tests for malformed REST Content-Length values."""
import json
import socket
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

from slice import knowledge, rest


def _serve():
    tmp = tempfile.mkdtemp()
    rest.Handler.store = knowledge.KnowledgeStore(tmp)
    rest.Handler.token = None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), rest.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _raw_post(port, content_length, body=b""):
    if isinstance(content_length, str):
        content_length = content_length.encode("ascii")
    request = (b"POST /analyze HTTP/1.1\r\n"
               b"Host: 127.0.0.1\r\n"
               b"Content-Length: " + content_length + b"\r\n"
               b"\r\n" + body)
    response = b""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(request)
        sock.shutdown(socket.SHUT_WR)
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            response += chunk
    head, separator, response_body = response.partition(b"\r\n\r\n")
    if not separator:
        raise AssertionError("server closed the connection without responding")
    lines = head.split(b"\r\n")
    status = int(lines[0].split(b" ", 2)[1])
    headers = {}
    for line in lines[1:]:
        name, value = line.split(b":", 1)
        headers[name.lower()] = value.strip()
    return status, headers, response_body


class TestRestContentLength(unittest.TestCase):
    def setUp(self):
        self.srv = _serve()
        self.port = self.srv.server_address[1]
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def test_malformed_content_length_returns_json_400(self):
        for value in ("abc", "1.5", "1 "):
            with self.subTest(content_length=value):
                status, headers, body = _raw_post(self.port, value)
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(body),
                                 {"error": "invalid Content-Length"})
                self.assertEqual(int(headers[b"content-length"]), len(body))

    def test_existing_length_boundaries_are_unchanged(self):
        for value in ("0", "-1", str(25 * 1024 * 1024 + 1)):
            with self.subTest(content_length=value):
                status, headers, body = _raw_post(self.port, value)
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(body),
                                 {"error": "empty or >25MB body"})
                self.assertEqual(int(headers[b"content-length"]), len(body))

    def test_valid_positive_content_length_still_reaches_analysis(self):
        status, headers, body = _raw_post(self.port, "1", b"x")
        self.assertEqual(status, 415)
        self.assertEqual(json.loads(body),
                         {"error": "not a PNG / BMP / JPEG / WEBP image"})
        self.assertEqual(int(headers[b"content-length"]), len(body))


if __name__ == "__main__":
    unittest.main()

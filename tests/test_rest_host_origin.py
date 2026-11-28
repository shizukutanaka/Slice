"""Loopback REST server browser-boundary checks.

A server bound to 127.0.0.1 is still reachable from a victim's browser:
DNS rebinding supplies a non-loopback Host, and a cross-site page can
POST directly to the loopback address. Host and Origin are the only
browser-visible signals that separate those requests from the viewer.
"""
import http.client
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

from slice import bitmap, knowledge, rest
from tests import synthetic_person


class TestRestHostOrigin(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        rest.Handler.store = knowledge.KnowledgeStore(self._tmp.name)
        rest.Handler.token = None
        rest.Handler.metering = None
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), rest.Handler)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.shutdown)
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self._tmp.cleanup)

    def _get_with_host(self, host):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.putrequest("GET", "/health", skip_host=True)
        c.putheader("Host", host)
        c.endheaders()
        r = c.getresponse()
        body = json.loads(r.read())
        c.close()
        return r.status, body

    def _post_analyze(self, origin=None):
        raw = bitmap.encode_png(synthetic_person())
        headers = {"Content-Type": "application/octet-stream"}
        if origin is not None:
            headers["Origin"] = origin
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        c.request("POST", "/analyze?save=1", body=raw, headers=headers)
        r = c.getresponse()
        body = json.loads(r.read())
        c.close()
        return r.status, body

    def test_dns_rebinding_host_rejected(self):
        status, body = self._get_with_host("evil.example")
        self.assertEqual(status, 400)
        self.assertIn("loopback", body["error"])

    def test_loopback_hosts_accepted(self):
        for host in ("127.0.0.1", f"127.0.0.1:{self.port}",
                     "localhost", f"localhost:{self.port}"):
            with self.subTest(host=host):
                self.assertEqual(self._get_with_host(host)[0], 200)

    def test_malformed_hosts_rejected(self):
        for host in ("", "127.0.0.1:70000", "127.0.0.1:notaport",
                     "127.0.0.1:" + "9" * 5000):
            with self.subTest(host=host[:40]):
                self.assertEqual(self._get_with_host(host)[0], 400)

    def test_ipv6_loopback_host_accepted(self):
        self.assertEqual(self._get_with_host("[::1]")[0], 200)
        self.assertEqual(self._get_with_host("[::1]:8000")[0], 200)

    def test_cross_site_origin_cannot_save(self):
        status, body = self._post_analyze("https://evil.example")
        self.assertEqual(status, 403)
        self.assertIn("origin", body["error"])
        self.assertEqual(rest.Handler.store.list(), [])

    def test_null_origin_rejected(self):
        status, _ = self._post_analyze("null")
        self.assertEqual(status, 403)
        self.assertEqual(rest.Handler.store.list(), [])

    def test_loopback_origin_accepted(self):
        status, body = self._post_analyze(f"http://localhost:{self.port}")
        self.assertEqual(status, 200)
        self.assertIn("overlay_url", body)

    def test_programmatic_post_without_origin_still_accepted(self):
        status, body = self._post_analyze()
        self.assertEqual(status, 200)
        self.assertIn("overlay_url", body)


if __name__ == "__main__":
    unittest.main()

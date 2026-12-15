import gzip
import os
import socket
import unittest
from unittest.mock import patch

from agent.engine import LocalAgent
from agent.tool_manager import (
    MAX_HTTP_RESPONSE_SIZE,
    _decode_body,
    _display_header,
    _parse_curl,
    http_request,
    safe_path,
    validate_url,
)


class NetworkSafetyTests(unittest.TestCase):
    def test_private_addresses_are_denied_by_default(self):
        with patch.dict(os.environ, {"AI_AGENT_ALLOW_PRIVATE_NETWORK": "0"}):
            for url in (
                "http://127.0.0.1/",
                "http://192.168.1.10/",
                "http://localhost/",
            ):
                with self.subTest(url=url), self.assertRaisesRegex(
                    ValueError, "Private and local"
                ):
                    validate_url(url)

    def test_public_hostname_resolving_to_private_address_is_denied(self):
        private_result = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.8", 443))
        ]
        with (
            patch.dict(os.environ, {"AI_AGENT_ALLOW_PRIVATE_NETWORK": "0"}),
            patch("agent.tool_manager.socket.getaddrinfo", return_value=private_result),
            self.assertRaisesRegex(ValueError, "Private and local"),
        ):
            validate_url("https://example.test/")

    def test_url_credentials_must_use_auth_parameter(self):
        with self.assertRaisesRegex(ValueError, "auth argument"):
            validate_url("https://user:password@example.test/")

    def test_authentication_headers_are_redacted_from_reports(self):
        self.assertEqual(_display_header("Authorization", "Bearer secret"), "[redacted]")
        self.assertEqual(_display_header("Set-Cookie", "session=secret"), "[redacted]")
        self.assertEqual(_display_header("Content-Type", "application/json"), "application/json")

    def test_workspace_paths_cannot_escape_the_project(self):
        with self.assertRaisesRegex(PermissionError, "outside project"):
            safe_path("../outside.txt")
        with self.assertRaisesRegex(PermissionError, "outside project"):
            _parse_curl("curl https://example.com/ --data @/etc/passwd")

    def test_mutating_request_method_must_be_supported(self):
        with self.assertRaisesRegex(ValueError, "Unsupported HTTP method"):
            http_request(method="TRACE", url="https://8.8.8.8/")

    def test_invalid_ssl_and_timeout_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            http_request(url="https://8.8.8.8/", verify_ssl="disabled-ish")
        with self.assertRaisesRegex(ValueError, "timeout must be a number"):
            http_request(url="https://8.8.8.8/", timeout="soon")

    def test_compressed_response_decompression_is_bounded(self):
        compressed = gzip.compress(b"x" * (MAX_HTTP_RESPONSE_SIZE + 100))
        body, note = _decode_body(compressed, {"content-encoding": "gzip"})

        self.assertEqual(len(body), MAX_HTTP_RESPONSE_SIZE)
        self.assertIn("truncated", note)

    def test_tool_request_requires_explicit_send_and_exact_host(self):
        self.assertEqual(
            LocalAgent._allowed_target(
                "http_request",
                {"method": "POST", "url": "https://example.com"},
                "Explain this request to example.com",
                [],
            ),
            (False, "request"),
        )
        self.assertEqual(
            LocalAgent._allowed_target(
                "fetch_url",
                {"url": "https://evil-example.com"},
                "Fetch https://example.com",
                [],
            ),
            (False, "evil-example.com"),
        )
        self.assertEqual(
            LocalAgent._allowed_target(
                "http_request",
                {"method": "DELETE", "url": "https://example.com"},
                "Send a request to https://example.com",
                [],
            ),
            (False, "explicit HTTP method required"),
        )


if __name__ == "__main__":
    unittest.main()

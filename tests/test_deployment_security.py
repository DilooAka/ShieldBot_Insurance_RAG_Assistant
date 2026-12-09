from __future__ import annotations

import unittest

from shieldbot.ui.deployment_security import is_loopback_host, resolve_launch_auth


class DeploymentSecurityTests(unittest.TestCase):
    def test_loopback_hosts_are_recognised(self):
        for host in ("localhost", "localhost.", "127.0.0.1", "::1", "[::1]"):
            with self.subTest(host=host):
                self.assertTrue(is_loopback_host(host))

    def test_network_hosts_are_not_treated_as_loopback(self):
        for host in ("0.0.0.0", "192.168.1.20", "example.com", "::"):
            with self.subTest(host=host):
                self.assertFalse(is_loopback_host(host))

    def test_localhost_can_run_without_auth(self):
        self.assertIsNone(resolve_launch_auth("127.0.0.1", False, environ={}))

    def test_non_loopback_host_requires_auth(self):
        with self.assertRaisesRegex(RuntimeError, "refuses unauthenticated network access"):
            resolve_launch_auth("0.0.0.0", False, environ={})

    def test_share_link_requires_auth_even_on_localhost(self):
        with self.assertRaisesRegex(RuntimeError, "--share"):
            resolve_launch_auth("127.0.0.1", True, environ={})

    def test_valid_auth_is_returned_for_network_launch(self):
        credentials = {
            "SHIELDBOT_UI_AUTH_USERNAME": "shieldbot-admin",
            "SHIELDBOT_UI_AUTH_PASSWORD": "A-strong-demo-password-2026",
        }
        self.assertEqual(
            resolve_launch_auth("0.0.0.0", False, environ=credentials),
            ("shieldbot-admin", "A-strong-demo-password-2026"),
        )

    def test_incomplete_credentials_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Set both"):
            resolve_launch_auth(
                "localhost", False,
                environ={"SHIELDBOT_UI_AUTH_USERNAME": "shieldbot-admin"},
            )

    def test_weak_password_is_rejected_even_for_localhost(self):
        credentials = {
            "SHIELDBOT_UI_AUTH_USERNAME": "shieldbot-admin",
            "SHIELDBOT_UI_AUTH_PASSWORD": "short-password",
        }
        with self.assertRaisesRegex(ValueError, "between 16 and 1024"):
            resolve_launch_auth("localhost", False, environ=credentials)

    def test_placeholder_password_is_rejected(self):
        credentials = {
            "SHIELDBOT_UI_AUTH_USERNAME": "shieldbot-admin",
            "SHIELDBOT_UI_AUTH_PASSWORD": "replace_with_a_secure_password",
        }
        with self.assertRaisesRegex(ValueError, "placeholder"):
            resolve_launch_auth("localhost", False, environ=credentials)

    def test_credentials_can_also_protect_local_launch(self):
        credentials = {
            "SHIELDBOT_UI_AUTH_USERNAME": "shieldbot-admin",
            "SHIELDBOT_UI_AUTH_PASSWORD": "A-strong-demo-password-2026",
        }
        self.assertEqual(
            resolve_launch_auth("localhost", False, environ=credentials),
            ("shieldbot-admin", "A-strong-demo-password-2026"),
        )


if __name__ == "__main__":
    unittest.main()

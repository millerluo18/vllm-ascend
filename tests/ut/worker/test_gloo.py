# SPDX-License-Identifier: Apache-2.0
import os
import socket
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.worker import gloo


class TestGlooInterface(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    @patch.object(gloo.psutil, "net_if_stats")
    @patch.object(gloo.psutil, "net_if_addrs")
    @patch.object(gloo.socket, "socket")
    def test_route_selection(self, sock, addresses, stats):
        route = sock.return_value.__enter__.return_value
        route.getsockname.return_value = ("10.0.0.2", 1234)
        addresses.return_value = {
            "storage": [SimpleNamespace(family=socket.AF_INET, address="192.168.1.2")],
            "eth1.20": [SimpleNamespace(family=socket.AF_INET, address="10.0.0.2")],
        }
        for speed, up, override, expected in [
            (200000, True, None, "eth1.20"),
            (200000, True, "eth0", "eth0"),
            (50000, True, None, None),
            (100000, False, None, None),
        ]:
            with self.subTest(speed=speed, up=up, override=override):
                os.environ.pop("GLOO_SOCKET_IFNAME", None)
                if override:
                    os.environ["GLOO_SOCKET_IFNAME"] = override
                stats.return_value = {
                    "storage": SimpleNamespace(isup=True, speed=400000),
                    "eth1.20": SimpleNamespace(isup=up, speed=speed),
                }
                gloo.configure_gloo_interface("10.0.0.1", 29501)
                self.assertEqual(os.environ.get("GLOO_SOCKET_IFNAME"), expected)

    @patch.dict(os.environ, {}, clear=True)
    def test_route_failure(self):
        with patch.object(gloo.socket, "socket", side_effect=OSError):
            gloo.configure_gloo_interface("10.0.0.1", 29501)
        self.assertNotIn("GLOO_SOCKET_IFNAME", os.environ)

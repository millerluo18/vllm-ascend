# SPDX-License-Identifier: Apache-2.0
import logging
import os
import socket
from ipaddress import IPv4Address

import psutil

logger = logging.getLogger(__name__)


def configure_gloo_interface(master_addr: str, master_port: int) -> None:
    """Prefer the rendezvous route when it uses a high-speed host link."""
    if "GLOO_SOCKET_IFNAME" in os.environ:
        return
    try:
        # UDP connect asks the kernel for the source address without sending data.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((master_addr, master_port))
            source = sock.getsockname()[0]
        if IPv4Address(source).is_loopback:
            return
        interfaces = [
            name
            for name, addresses in psutil.net_if_addrs().items()
            if any(addr.family == socket.AF_INET and addr.address == source for addr in addresses)
        ]
        if len(interfaces) != 1:
            return
        name = interfaces[0]
        stats = psutil.net_if_stats().get(name)
        if stats and stats.isup and stats.speed > 50_000:
            os.environ["GLOO_SOCKET_IFNAME"] = name
            logger.info("Selected GLOO_SOCKET_IFNAME=%s (%d Mbit/s)", name, stats.speed)
    except (OSError, ValueError, psutil.Error) as exc:
        logger.warning("Could not determine Gloo interface, using PyTorch default: %s", exc)

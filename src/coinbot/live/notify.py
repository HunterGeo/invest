"""Optional push notifications (Discord / Slack / generic webhook). Never raises."""

from __future__ import annotations

import logging

import requests

log = logging.getLogger("coinbot.notify")


class Notifier:
    def __init__(self, webhook_url: str | None, prefix: str = "[coinbot]") -> None:
        self.url = webhook_url or None
        self.prefix = prefix

    def send(self, message: str) -> None:
        text = f"{self.prefix} {message}"
        log.info("NOTIFY %s", text)
        if not self.url:
            return
        if "discord" in self.url:
            payload = {"content": text[:1900]}
        else:  # Slack incoming webhooks and most generic receivers accept {"text": ...}
            payload = {"text": text}
        try:
            requests.post(self.url, json=payload, timeout=5)
        except Exception as e:  # noqa: BLE001 - notifications must never break trading
            log.warning("notification failed: %s", e)

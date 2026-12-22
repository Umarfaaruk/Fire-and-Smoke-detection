"""SMS alerts through Twilio."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from fire_smoke.errors import FireSmokeError

log = logging.getLogger(__name__)

RETRY_SECONDS = 30.0


@dataclass(frozen=True)
class TwilioSettings:
    account_sid: str
    auth_token: str
    from_number: str
    to_number: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> TwilioSettings:
        env = os.environ if env is None else env
        names = (
            "TWILIO_ACCOUNT_SID",
            "TWILIO_AUTH_TOKEN",
            "TWILIO_FROM_NUMBER",
            "ALERT_TO_NUMBER",
        )
        values = [env.get(name, "").strip() for name in names]
        missing = [name for name, value in zip(names, values, strict=True) if not value]
        if missing:
            raise FireSmokeError(
                f"SMS alerts need these settings: {', '.join(missing)}. "
                "Copy .env.example to .env and fill them in."
            )
        return cls(*values)


class SmsAlerter:
    """Sends SMS messages, at most one per cooldown period."""

    def __init__(
        self,
        settings: TwilioSettings,
        cooldown: float = 300.0,
        client=None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if client is None:
            from twilio.rest import Client

            client = Client(settings.account_sid, settings.auth_token)
        self._client = client
        self._settings = settings
        self._cooldown = cooldown
        self._clock = clock
        self._next_allowed: float | None = None

    def send(self, body: str) -> bool:
        """Send ``body`` unless the cooldown is active. Return True if it was accepted.

        A failed SMS is logged, not raised, so that detection keeps running. It is
        tried again after a short wait.
        """
        now = self._clock()
        if self._next_allowed is not None and now < self._next_allowed:
            return False

        from requests.exceptions import RequestException
        from twilio.base.exceptions import TwilioException

        try:
            message = self._client.messages.create(
                body=body,
                from_=self._settings.from_number,
                to=self._settings.to_number,
            )
        except (TwilioException, RequestException) as error:
            log.error("Could not send the SMS alert: %s", error)
            self._next_allowed = now + min(RETRY_SECONDS, self._cooldown)
            return False

        self._next_allowed = now + self._cooldown
        log.info("SMS alert sent (%s)", message.sid)
        return True

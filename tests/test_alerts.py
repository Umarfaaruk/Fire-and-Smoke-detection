from types import SimpleNamespace

import pytest
from twilio.base.exceptions import TwilioRestException

from fire_smoke.alerts import RETRY_SECONDS, SmsAlerter, TwilioSettings
from fire_smoke.errors import FireSmokeError

SETTINGS = TwilioSettings("AC1", "token", "+10000000000", "+910000000000")


class FakeClient:
    def __init__(self):
        self.sent = []
        self.error = None
        self.messages = self

    def create(self, **message):
        if self.error:
            raise self.error
        self.sent.append(message)
        return SimpleNamespace(sid="SM1")


@pytest.fixture
def setup():
    client, now = FakeClient(), [0.0]
    return client, now, SmsAlerter(SETTINGS, cooldown=300, client=client, clock=lambda: now[0])


def test_missing_settings_are_named():
    with pytest.raises(FireSmokeError, match="TWILIO_AUTH_TOKEN, ALERT_TO_NUMBER"):
        TwilioSettings.from_env({"TWILIO_ACCOUNT_SID": "AC1", "TWILIO_FROM_NUMBER": "+1"})


def test_sends_one_message_per_cooldown(setup):
    client, now, alerter = setup
    assert alerter.send("Fire")
    now[0] = 299
    assert not alerter.send("Fire")
    now[0] = 300
    assert alerter.send("Fire")
    assert client.sent == [{"body": "Fire", "from_": "+10000000000", "to": "+910000000000"}] * 2


def test_failure_does_not_raise_and_is_retried_sooner(setup):
    client, now, alerter = setup
    client.error = TwilioRestException(400, "/Messages")
    assert not alerter.send("Fire")
    client.error = None
    assert not alerter.send("Fire")
    now[0] = RETRY_SECONDS
    assert alerter.send("Fire")

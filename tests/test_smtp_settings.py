import pytest

from stock_analyzer.config import Settings
from stock_analyzer.reporting.smtp import SmtpServer


def test_smtp_reads_settings_not_only_the_process_environment():
    s = Settings(smtp_host="mail.example", smtp_username="me", smtp_password="pw",
                 smtp_port=465, smtp_use_ssl=True, smtp_from=None)  # fmt: skip
    server = SmtpServer(s)
    assert (server.host, server.port, server.use_ssl, server.sender) == (
        "mail.example", 465, True, "me",
    )  # fmt: skip


def test_missing_smtp_settings_are_named():
    s = Settings(smtp_host=None, smtp_username=None, smtp_password="pw")
    with pytest.raises(RuntimeError, match="SMTP_HOST, SMTP_USERNAME"):
        SmtpServer(s)

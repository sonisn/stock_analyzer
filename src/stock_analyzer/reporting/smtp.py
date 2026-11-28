"""SMTP transport — credentials from Settings (SMTP_* in the environment
or `.env`), sends HTML or plain mail."""

from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage

from ..config import Settings
from ..logging import get_logger

logger = get_logger(__name__)

SMTP_TIMEOUT_SECONDS = 15


class SmtpServer:
    """SMTP client configured from Settings.

    Required: SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD.
    Optional: SMTP_PORT (default 587), SMTP_FROM (default = username),
    SMTP_USE_SSL (SSL on 465, otherwise STARTTLS), SMTP_INSECURE_SKIP_VERIFY.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        s = settings or Settings()
        missing = [
            name
            for name, value in (
                ("SMTP_HOST", s.smtp_host),
                ("SMTP_USERNAME", s.smtp_username),
                ("SMTP_PASSWORD", s.smtp_password),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(f"Missing required SMTP settings: {', '.join(missing)}")
        self.host: str = s.smtp_host or ""
        self.port = s.smtp_port
        self.username: str = s.smtp_username or ""
        self.password: str = s.smtp_password or ""
        self.sender = s.smtp_from or self.username
        self.use_ssl = s.smtp_use_ssl
        self.skip_verify = s.smtp_insecure_skip_verify

    def _ssl_context(self) -> ssl.SSLContext:
        ctx = ssl.create_default_context()
        if self.skip_verify:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        return ctx

    def send_email(
        self,
        to: str,
        subject: str,
        content: str,
        *,
        content_type: str = "plain",
        inline_images: dict[str, bytes] | None = None,
        attachments: list[tuple[str, bytes, str]] | None = None,
    ) -> None:
        """Send an email.

        - `inline_images` (CID → PNG bytes) renders inside the HTML body via `cid:<key>`.
        - `attachments` is a list of (filename, bytes, mime_subtype) tuples;
          each becomes a downloadable attachment. mime_subtype is the slash-suffix,
          e.g. "pdf" for application/pdf, "csv" for text/csv.
        """
        msg = EmailMessage()
        msg["From"] = self.sender
        msg["To"] = to
        msg["Subject"] = subject

        if inline_images and content_type == "html":
            msg.set_content("This message contains images. View it in an HTML-capable client.")
            msg.add_alternative(content, subtype="html")
            html_part = next(
                p
                for p in msg.iter_parts()
                if isinstance(p, EmailMessage) and p.get_content_type() == "text/html"
            )
            for cid, img_bytes in inline_images.items():
                html_part.add_related(
                    img_bytes,
                    maintype="image",
                    subtype="png",
                    cid=f"<{cid}>",
                )
        else:
            msg.set_content(content, subtype=content_type)

        for filename, data, mime_subtype in attachments or []:
            maintype = "application"
            subtype = mime_subtype
            if mime_subtype.startswith("text/"):
                maintype, subtype = "text", mime_subtype.removeprefix("text/")
            elif mime_subtype.startswith("image/"):
                maintype, subtype = "image", mime_subtype.removeprefix("image/")
            msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=filename)

        logger.info(
            "Sending email to %s (subject=%r, inline_images=%d, attachments=%d)",
            to,
            subject,
            len(inline_images) if inline_images else 0,
            len(attachments) if attachments else 0,
        )
        context = self._ssl_context()
        if self.use_ssl:
            with smtplib.SMTP_SSL(
                self.host, self.port, context=context, timeout=SMTP_TIMEOUT_SECONDS
            ) as server:
                server.login(self.username, self.password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(self.host, self.port, timeout=SMTP_TIMEOUT_SECONDS) as server:
                server.starttls(context=context)
                server.login(self.username, self.password)
                server.send_message(msg)
        logger.info("Email sent")

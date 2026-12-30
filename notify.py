"""Envoi réel d'e-mails (SMTP) et de SMS (Twilio), activés par variables d'environnement.

Sans configuration, les fonctions ne font rien et retournent False : les alertes restent
visibles dans l'application (notifications).

    NOSHOWS_SMTP_HOST, NOSHOWS_SMTP_PORT (587), NOSHOWS_SMTP_USER, NOSHOWS_SMTP_PASSWORD, NOSHOWS_MAIL_FROM
    NOSHOWS_TWILIO_SID, NOSHOWS_TWILIO_TOKEN, NOSHOWS_TWILIO_FROM
"""
import base64
import logging
import os
import smtplib
import urllib.parse
import urllib.request
from email.message import EmailMessage

log = logging.getLogger("noshows.notify")


def email_enabled() -> bool:
    return bool(os.environ.get("NOSHOWS_SMTP_HOST") and os.environ.get("NOSHOWS_MAIL_FROM"))


def sms_enabled() -> bool:
    return all(os.environ.get(k) for k in ("NOSHOWS_TWILIO_SID", "NOSHOWS_TWILIO_TOKEN", "NOSHOWS_TWILIO_FROM"))


def send_email(to: str, subject: str, body: str) -> bool:
    if not to or not email_enabled():
        return False
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = os.environ["NOSHOWS_MAIL_FROM"], to, subject
    msg.set_content(body)
    try:
        with smtplib.SMTP(os.environ["NOSHOWS_SMTP_HOST"], int(os.environ.get("NOSHOWS_SMTP_PORT", "587")),
                          timeout=10) as s:
            s.starttls()
            if os.environ.get("NOSHOWS_SMTP_USER"):
                s.login(os.environ["NOSHOWS_SMTP_USER"], os.environ.get("NOSHOWS_SMTP_PASSWORD", ""))
            s.send_message(msg)
        return True
    except Exception:
        log.exception("Échec d'envoi d'e-mail")
        return False


def send_sms(to: str, body: str) -> bool:
    if not to or not sms_enabled():
        return False
    sid, token = os.environ["NOSHOWS_TWILIO_SID"], os.environ["NOSHOWS_TWILIO_TOKEN"]
    data = urllib.parse.urlencode({"To": to, "From": os.environ["NOSHOWS_TWILIO_FROM"], "Body": body}).encode()
    req = urllib.request.Request(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json", data=data)
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{sid}:{token}".encode()).decode())
    try:
        with urllib.request.urlopen(req, timeout=10):
            return True
    except Exception:
        log.exception("Échec d'envoi de SMS")
        return False

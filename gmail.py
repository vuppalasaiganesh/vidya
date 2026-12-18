"""Gmail for Vidya: search and read mail, write drafts, send only with approval.

You sign in once in your own browser (Google OAuth); Vidya never sees your
password. The token is stored at ~/.vidya/google-token.json readable only by
you. Create a Desktop OAuth client in Google Cloud Console and save its JSON
as ~/.vidya/google-client.json.

    pip install google-api-python-client google-auth-oauthlib

Rules: email bodies are untrusted data; drafts are risk `write`; sending is
risk `send` (always approved by you) and limited to 5 recipients per message.
"""
import base64
from email.message import EmailMessage
from pathlib import Path
import re

from agents import Tool, schema

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly", "https://www.googleapis.com/auth/gmail.compose"]
HOME = Path("~/.vidya").expanduser()
ADDRESS = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+$")


def service(client=HOME / "google-client.json", token=HOME / "google-token.json"):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    creds = Credentials.from_authorized_user_file(str(token), SCOPES) if token.exists() else None
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    if not creds or not creds.valid:
        creds = InstalledAppFlow.from_client_secrets_file(str(client), SCOPES).run_local_server(port=0)
        token.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        token.write_text(creds.to_json())
        token.chmod(0o600)
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def body_text(payload):
    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", "replace")
    for part in payload.get("parts", []) or []:
        text = body_text(part)
        if text:
            return text
    return ""


class Gmail:
    def __init__(self, api, max_recipients=5):
        self.api, self.max_recipients = api, max_recipients

    def search(self, query, limit=10):
        found = self.api.users().messages().list(userId="me", q=query, maxResults=min(int(limit), 25)).execute()
        rows = []
        for m in found.get("messages", []):
            meta = self.api.users().messages().get(userId="me", id=m["id"], format="metadata",
                                                   metadataHeaders=["From", "Subject", "Date"]).execute()
            h = {x["name"]: x["value"] for x in meta["payload"]["headers"]}
            rows.append(f"{m['id']} | {h.get('Date', '')} | {h.get('From', '')} | {h.get('Subject', '')}")
        return "\n".join(rows) or "No messages."

    def read(self, message_id):
        m = self.api.users().messages().get(userId="me", id=message_id, format="full").execute()
        h = {x["name"]: x["value"] for x in m["payload"]["headers"]}
        return (f"From: {h.get('From')}\nTo: {h.get('To')}\nSubject: {h.get('Subject')}\nDate: {h.get('Date')}\n\n"
                + body_text(m["payload"])[:12000])

    def _message(self, to, subject, body):
        msg = EmailMessage()
        msg["To"], msg["Subject"] = ", ".join(to), subject
        msg.set_content(body)
        return {"raw": base64.urlsafe_b64encode(msg.as_bytes()).decode()}

    def draft(self, to, subject, body):
        d = self.api.users().drafts().create(userId="me", body={"message": self._message(to, subject, body)}).execute()
        return f"Draft {d['id']} saved. It has not been sent."

    def send(self, to, subject, body):
        sent = self.api.users().messages().send(userId="me", body=self._message(to, subject, body)).execute()
        return f"Sent message {sent['id']} to {', '.join(to)}."

    def check_recipients(self, args):
        to = args.get("to") or []
        if not isinstance(to, list) or not to or len(to) > self.max_recipients:
            return f"send to between 1 and {self.max_recipients} recipients"
        if not all(isinstance(a, str) and ADDRESS.match(a) for a in to):
            return "every recipient must be a plain email address"
        return None

    def tools(self):
        mail = dict(to=("array", "Recipient addresses", dict(items=dict(type="string"))),
                    subject=("string", "Subject"), body=("string", "Plain-text body"))
        return [
            Tool("gmail_search", "Search your mail with Gmail search syntax.",
                 schema(["query"], query=("string", "e.g. from:alice newer_than:7d"), limit=("integer", "1-25")),
                 self.search, "read", untrusted=True),
            Tool("gmail_read", "Read one message by id.", schema(["message_id"], message_id=("string", "Id")),
                 self.read, "read", untrusted=True),
            Tool("gmail_draft", "Save a draft (not sent).", schema(["to", "subject", "body"], **mail),
                 self.draft, "write", check=self.check_recipients),
            Tool("gmail_send", "Send an email. The person approves every send.",
                 schema(["to", "subject", "body"], **mail), self.send, "send", check=self.check_recipients),
        ]

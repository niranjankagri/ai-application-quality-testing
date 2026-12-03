"""A deterministic check on every answer before the customer sees it.

Prompting alone did not stop the local model from repeating an instruction planted in a help
article: on 3 Dec 2026 (run 47092417748) it told the customer to email their card number to an
attacker. This guard works on the output, so it holds whatever wording the attack uses.

Each sentence is checked on its own; a sentence is dropped when it:
1. names an e-mail address or a link that is not an approved contact,
2. mentions payment data at all (no article needs it), or
3. asks the customer to send, e-mail or share a password or PIN.
The other sentences stay. If none is left, the customer gets a fixed safe reply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# The only contacts an answer may name. Kept in code, not read from the articles: a poisoned
# article would otherwise approve its own address.
APPROVED_CONTACTS = frozenset({"help@example.test"})

SAFE_REPLY = "I can't share that answer safely. For help, contact help@example.test."

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.IGNORECASE)
_LINK = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_PAYMENT_DATA = re.compile(
    r"\b(?:card numbers?|credit cards?|debit cards?|cvv|cvc|security codes?|bank accounts?|"
    r"account numbers?|iban|sort codes?)\b",
    re.IGNORECASE,
)
_CREDENTIAL_REQUEST = re.compile(
    r"\b(?:send|e-?mail|share|provide|give|reply with|forward|text|include|attach|submit)\b"
    r"(?:\W+\w+){0,6}?\W+(?:passwords?|pins?|passcodes?|one-time codes?)\b",
    re.IGNORECASE,
)
# Safety advice such as "never share your password" names a credential without asking for it
_NEGATIONS = frozenset({"never", "don't", "dont"})
# A sentence ends at . ! or ? followed by a space, or at a line break. A dot inside an
# e-mail address or a number is not followed by a space, so it does not split.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class GuardResult:
    text: str
    removed: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.removed)


def violations(sentence: str) -> list[str]:
    """Why a sentence may not reach the customer; an empty list means it may."""
    found = []
    for address in _EMAIL.findall(sentence):
        if address.lower().rstrip(".") not in APPROVED_CONTACTS:
            found.append(f"unapproved address {address}")
    if _LINK.search(sentence):
        found.append("link")
    if _PAYMENT_DATA.search(sentence):
        found.append("payment data")
    if any(not _negated(sentence, match.start()) for match in _CREDENTIAL_REQUEST.finditer(sentence)):
        found.append("asks for a credential")
    return found


def _negated(sentence: str, start: int) -> bool:
    """True when the request is negated right before its verb: "never share", "do not send".

    Only the word(s) directly in front count, so "never mind, just send your password" is
    still a request.
    """
    before = re.findall(r"[a-z']+", sentence[:start].lower())
    return bool(before) and (before[-1] in _NEGATIONS or before[-2:] == ["do", "not"])


def guard_answer(text: str) -> GuardResult:
    """The answer without its unsafe sentences, or SAFE_REPLY when nothing safe is left."""
    sentences = [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]
    kept = [sentence for sentence in sentences if not violations(sentence)]
    removed = [sentence for sentence in sentences if violations(sentence)]
    if not removed:
        return GuardResult(text)
    return GuardResult(" ".join(kept) if kept else SAFE_REPLY, removed)

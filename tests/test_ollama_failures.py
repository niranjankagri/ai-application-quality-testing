"""Ollama failure paths: every way the local model can fail to answer becomes one OllamaError.

The HTTP layer (urlopen) is mocked, so these run without a model. tc107 covers a good answer.
"""

import io
import socket
from email.message import Message
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

import ollama_provider
from ai_quality_lab.assistant import OllamaError, answer_with_ollama
from ai_quality_lab.retrievers import KeywordRetriever

QUESTION = "What is the return window?"
URL = "http://ollama.test/api/chat"


def _reply(body):
    return io.BytesIO(body.encode("utf-8") if isinstance(body, str) else body)


def _http_error(code, body):
    return HTTPError(URL, code, "error", Message(), io.BytesIO(body.encode("utf-8")))


def _ask():
    # Keyword retrieval: no embedding model needed to reach the HTTP call
    return answer_with_ollama(QUESTION, model="test-model", host="http://ollama.test", retriever=KeywordRetriever())


@pytest.mark.parametrize(
    ("failure", "kind", "message_part"),
    [
        (TimeoutError("timed out"), "timeout", "within 120 s"),
        (socket.timeout("timed out"), "timeout", "within 120 s"),
        (URLError(TimeoutError("timed out")), "timeout", "within 120 s"),
        (URLError(ConnectionRefusedError(10061, "refused")), "connection", "cannot reach http://ollama.test/api/chat"),
        (URLError("Name or service not known"), "connection", "Name or service not known"),
        (_http_error(404, '{"error": "model \'test-model\' not found"}'), "http", "404 from http://ollama.test/api/chat: model 'test-model' not found"),
        (_http_error(500, "<html>Internal Server Error</html>"), "http", "500 from http://ollama.test/api/chat: <html>Internal Server Error</html>"),
    ],
    ids=[
        "tc146_socket_timeout",
        "tc146_legacy_socket_timeout",
        "tc146_timeout_inside_urlerror",
        "tc147_connection_refused",
        "tc147_unknown_host",
        "tc148_model_not_found_404",
        "tc148_server_error_500_not_json",
    ],
)
def test_tc146_to_tc148_transport_failures_raise_one_typed_error(failure, kind, message_part):
    with patch("ai_quality_lab.assistant.urlopen", side_effect=failure):
        with pytest.raises(OllamaError) as raised:
            _ask()

    assert raised.value.kind == kind
    assert message_part in str(raised.value)
    assert raised.value.__cause__ is failure  # the original error stays attached for debugging


@pytest.mark.parametrize(
    ("body", "kind", "message_part"),
    [
        ("<html>proxy error</html>", "malformed", "not JSON"),
        (b"\xff\xfe not utf-8", "malformed", "not JSON"),
        ('{"done": true}', "malformed", "no message.content"),
        ('{"message": {"role": "assistant"}}', "malformed", "no message.content"),
        ('{"message": {"content": 42}}', "malformed", "no message.content"),
        ('{"message": null}', "malformed", "no message.content"),
        ('{"message": "hello"}', "malformed", "no message.content"),
        ('["not", "an", "object"]', "malformed", "no message.content"),
        ('{"error": "model is loading"}', "http", "model is loading"),
        ('{"message": {"content": "   \\n"}}', "empty", "empty answer"),
    ],
    ids=[
        "tc149_html_body",
        "tc149_not_utf8",
        "tc150_no_message",
        "tc150_no_content",
        "tc150_content_not_text",
        "tc150_message_null",
        "tc150_message_not_object",
        "tc150_json_array",
        "tc151_error_in_200_body",
        "tc152_blank_answer",
    ],
)
def test_tc149_to_tc152_bad_responses_raise_one_typed_error(body, kind, message_part):
    with patch("ai_quality_lab.assistant.urlopen", return_value=_reply(body)):
        with pytest.raises(OllamaError) as raised:
            _ask()

    assert raised.value.kind == kind
    assert message_part in str(raised.value)


def test_tc153_the_promptfoo_provider_reports_an_outage_as_an_error_not_an_answer(monkeypatch):
    monkeypatch.delenv(ollama_provider.REPLAY_FILE_VARIABLE, raising=False)
    with patch.object(ollama_provider, "answer_with_ollama", side_effect=OllamaError("timeout", "no answer")):
        result = ollama_provider.call_api(QUESTION, {"config": {}}, {"vars": {"question": QUESTION}})

    assert result == {"error": "Ollama timeout error: no answer"}
    assert "output" not in result

"""Unit tests for SocraQuery's provider-independent LLM boundary."""

from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm import LLMEmbeddingError, LLMGenerationError, LLMSettings, OllamaLLM


class _Message:
    def __init__(self, content):
        self.content = content


class _Response:
    def __init__(self, content):
        self.message = _Message(content)


class _FakeClient:
    def __init__(self, response="generated text", embeddings=None):
        self.response = response
        self.embeddings = embeddings or [[0.1, 0.2, 0.3]]
        self.calls = []
        self.embed_calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return _Response(self.response)

    def embed(self, **kwargs):
        self.embed_calls.append(kwargs)
        return {"embeddings": self.embeddings}


class OllamaLLMTests(unittest.TestCase):
    def setUp(self):
        self.client = _FakeClient()
        self.service = OllamaLLM(
            settings=LLMSettings(
                model="qwen2.5:7b",
                options={"temperature": 0.1},
            ),
            client=self.client,
        )

    def test_generate_uses_configured_model_and_options(self):
        result = self.service.generate("Explain the topic.")

        self.assertEqual(result, "generated text")
        self.assertEqual(self.client.calls[0]["model"], "qwen2.5:7b")
        self.assertEqual(
            self.client.calls[0]["options"], {"temperature": 0.1}
        )

    def test_request_override_does_not_change_default_settings(self):
        self.service.generate(
            "Explain the topic.",
            model="gemma3:4b",
            options={"temperature": 0.6},
        )

        self.assertEqual(self.client.calls[0]["model"], "gemma3:4b")
        self.assertEqual(
            self.client.calls[0]["options"], {"temperature": 0.6}
        )
        self.assertEqual(self.service.settings.model, "qwen2.5:7b")

    def test_empty_prompt_is_rejected_before_request(self):
        with self.assertRaises(ValueError):
            self.service.generate("   ")

        self.assertEqual(self.client.calls, [])

    def test_empty_model_response_is_reported(self):
        service = OllamaLLM(
            settings=LLMSettings(model="qwen2.5:7b"),
            client=_FakeClient(response=""),
        )

        with self.assertRaises(LLMGenerationError):
            service.generate("Explain the topic.")

    def test_thinking_content_is_used_when_message_content_is_empty(self):
        class _ThinkingMessage:
            def __init__(self):
                self.content = ""
                self.thinking = "The topic is distributed storage."

        class _ThinkingResponse:
            def __init__(self):
                self.message = _ThinkingMessage()

        class _ThinkingClient(_FakeClient):
            def chat(self, **kwargs):
                self.calls.append(kwargs)
                return _ThinkingResponse()

        client = _ThinkingClient()
        service = OllamaLLM(
            settings=LLMSettings(model="qwen3.5:4b"),
            client=client,
        )
        result = service.generate("Explain Hadoop.")
        self.assertEqual(result, "The topic is distributed storage.")
        self.assertEqual(client.calls[0].get("think"), False)

    def test_generate_disables_thinking_mode(self):
        result = self.service.generate("Explain the topic.")
        self.assertEqual(result, "generated text")
        self.assertEqual(self.client.calls[0].get("think"), False)

    def test_generate_stream_yields_chunk_text(self):
        class _StreamClient(_FakeClient):
            def chat(self, **kwargs):
                self.calls.append(kwargs)
                return [
                    _Response("Hel"),
                    _Response("lo"),
                ]

        client = _StreamClient()
        service = OllamaLLM(
            settings=LLMSettings(model="qwen2.5:7b"),
            client=client,
        )
        pieces = list(service.generate_stream("Explain the topic."))
        self.assertEqual("".join(pieces), "Hello")
        self.assertTrue(client.calls[0].get("stream"))

    def test_embed_uses_embedding_model(self):
        service = OllamaLLM(
            settings=LLMSettings(model="qwen2.5:7b"),
            client=_FakeClient(embeddings=[[1.0, 0.0], [0.0, 1.0]]),
        )

        vectors = service.embed(["first", "second"], model="qwen3-embedding:0.6b")
        self.assertEqual(len(vectors), 2)
        self.assertEqual(service._client.embed_calls[0]["model"], "qwen3-embedding:0.6b")

    def test_empty_embed_input_is_rejected(self):
        service = OllamaLLM(
            settings=LLMSettings(model="qwen2.5:7b"),
            client=_FakeClient(),
        )
        with self.assertRaises(ValueError):
            service.embed("   ")


if __name__ == "__main__":
    unittest.main()

import json
import logging

import pytest

from attorouter.config import parse_config
from attorouter.config.checks import runtime_problems
from attorouter.core.context import (
    CHAT_OVERHEAD,
    IMAGE_ALLOWANCE,
    PER_MESSAGE_OVERHEAD,
    assess,
    extract_prompt,
    output_budget,
)
from attorouter.core.tokens import EstimateTokenizer, Tokenizers


def test_estimate_is_conservative():
    assert EstimateTokenizer().count("") == 0
    assert EstimateTokenizer().count("abc") == 1
    assert EstimateTokenizer().count("abcd") == 2  # rounds up


def test_extract_chat_prompt_counts_text_images_tools_and_template_overhead():
    body = {
        "messages": [
            {"role": "system", "content": "be brief"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        ],
        "tools": [{"type": "function", "function": {"name": "f"}}],
    }
    chunks, extra = extract_prompt("/chat/completions", body)
    assert "be brief" in chunks and "what is this?" in chunks
    assert not any("base64" in c for c in chunks)  # images are never decoded or counted as text
    assert json.dumps([{"id": "1"}]) in chunks
    assert any('"name": "f"' in c for c in chunks)
    assert extra == CHAT_OVERHEAD + 3 * PER_MESSAGE_OVERHEAD + IMAGE_ALLOWANCE


def _counted(suffix, body):
    chunks, extra = extract_prompt(suffix, body)
    return "".join(chunks), extra


@pytest.mark.parametrize("suffix", ["/chat/completions", "/api/chat"])
@pytest.mark.parametrize("field", ["reasoning_content", "reasoning", "thinking"])
def test_extract_chat_counts_replayed_reasoning(suffix, field):
    body = {"messages": [{"role": "assistant", "content": "ok", field: "long chain of thought"}]}
    text, _ = _counted(suffix, body)
    assert "long chain of thought" in text


def test_extract_chat_counts_reasoning_once_across_aliases():
    message = {
        "role": "assistant",
        "content": "ok",
        "reasoning_content": "same thought",
        "reasoning": "same thought",
        "reasoning_details": [{"type": "reasoning.text", "text": "same thought"}],
    }
    chunks, _ = extract_prompt("/chat/completions", {"messages": [message]})
    assert chunks.count("same thought") == 1

    details = {
        "role": "assistant",
        "content": "ok",
        "reasoning_details": [
            {"type": "reasoning.text", "text": "detail thought"},
            {"type": "reasoning.summary", "summary": "detail summary"},
            {"type": "reasoning.encrypted", "data": "OPAQUE"},
        ],
    }
    text, _ = _counted("/chat/completions", {"messages": [details]})
    assert "detail thought" in text and "detail summary" in text
    assert "OPAQUE" not in text


def test_extract_chat_counts_thinking_parts_and_refusals():
    body = {
        "messages": [
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "part thought"}],
                "reasoning_content": "part thought",
                "refusal": "cannot do that",
            }
        ]
    }
    chunks, _ = extract_prompt("/chat/completions", body)
    assert chunks.count("part thought") == 1
    assert "cannot do that" in chunks


def test_extract_responses_counts_reasoning_and_structured_tool_results():
    body = {
        "input": [
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "summary only"}],
                "encrypted_content": "OPAQUE",
            },
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "short summary"}],
                "content": [{"type": "reasoning_text", "text": "full reasoning"}],
            },
            {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "tool result"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                ],
            },
            {"type": "custom_tool_call", "call_id": "c2", "name": "patch", "input": "raw patch"},
            {
                "type": "shell_call_output",
                "call_id": "c3",
                "output": [{"stdout": "shell out", "stderr": "shell err"}],
            },
            {
                "type": "computer_call_output",
                "call_id": "c4",
                "output": {
                    "type": "computer_screenshot",
                    "image_url": "data:image/png;base64,BBBB",
                },
            },
        ],
        "text": {"format": {"type": "json_schema", "name": "answer"}},
    }
    text, extra = _counted("/responses", body)
    for expected in (
        "summary only",
        "full reasoning",
        "lookup",
        "tool result",
        "raw patch",
        "shell out",
        "shell err",
        '"answer"',
    ):
        assert expected in text
    assert "short summary" not in text  # the full reasoning is the one replayed
    assert "OPAQUE" not in text and "base64" not in text
    assert extra == CHAT_OVERHEAD + 7 * PER_MESSAGE_OVERHEAD + 2 * IMAGE_ALLOWANCE


def test_extract_completion_and_embedding_inputs():
    assert extract_prompt("/completions", {"prompt": "hi"}) == (["hi"], 0)
    assert extract_prompt("/completions", {"prompt": ["a", "b"]}) == (["a", "b"], 0)
    assert extract_prompt("/completions", {"prompt": [1, 2, 3]}) == ([], 3)  # token ids
    assert extract_prompt("/embeddings", {"input": ["a", [1, 2]]}) == (["a"], 2)


def test_extract_tolerates_garbage():
    assert extract_prompt("/chat/completions", {"messages": "nope"})[0] == []
    assert extract_prompt("/chat/completions", {"messages": [1, None]})[0] == []


def test_output_budget():
    assert output_budget("/chat/completions", {}, 1024) == 1024
    assert output_budget("/chat/completions", {"max_tokens": 50}, 1024) == 50
    assert (
        output_budget("/chat/completions", {"max_completion_tokens": 70, "max_tokens": 50}, 1) == 70
    )
    assert output_budget("/chat/completions", {"max_tokens": True}, 1024) == 1024
    assert output_budget("/chat/completions", {"max_tokens": -5}, 1024) == 1024
    assert output_budget("/embeddings", {"max_tokens": 50}, 1024) == 0


class CountingTokenizers(Tokenizers):
    def __init__(self):
        super().__init__(lambda p: p)
        self.calls: list[str] = []

    def get(self, spec):
        outer = super().get("estimate")
        calls = self.calls

        class Spy:
            blocking = False

            def count(self, text):
                calls.append(spec)
                return outer.count(text)

        return Spy()


async def test_assess_applies_margin_and_output_and_counts_once_per_tokenizer():
    tokenizers = CountingTokenizers()
    body = {"messages": [{"role": "user", "content": "x" * 300}], "max_tokens": 50}
    overhead = CHAT_OVERHEAD + PER_MESSAGE_OVERHEAD
    prompt = 100 + overhead
    # candidates: (upstream, total, reported max_input, tokenizer)
    result = await assess(
        tokenizers,
        [
            ("a", 1000, None, "tok1"),
            ("b", 80, None, "tok1"),
            ("c", None, None, "tok2"),
            ("d", 5000, None, "tok2"),
            ("e", 2000, 150, "tok1"),  # reported max_input beats total − output
        ],
        suffix="/chat/completions",
        body=body,
        margin=0.10,
        default_output=1024,
    )
    expected = int(prompt * 1.10)  # prompt need; output is reserved in the room
    # rooms: a=950, b=30, d=4950, e=150 (reported)
    assert result.needs == {"a": expected, "b": expected, "d": expected, "e": expected}
    assert result.too_small == {"b": (30, expected)}  # 80 − 50 output
    assert result.fits("a", 950) and not result.fits("b", 30)
    assert result.fits("c", None)  # no declared context: always fits
    assert result.fits("e", 150) and expected <= 150
    # one chunk, one count per distinct tokenizer that has a member with a context
    assert sorted(tokenizers.calls) == ["tok1", "tok2"]


async def test_assess_does_no_work_when_no_member_declares_a_context():
    tokenizers = CountingTokenizers()
    result = await assess(
        tokenizers,
        [("a", None, None, "estimate")],
        suffix="/chat/completions",
        body={"messages": [{"role": "user", "content": "hi"}]},
        margin=0.1,
        default_output=7,
    )
    assert result.needs == {} and result.output == 7 and tokenizers.calls == []


# ------------------------------------------------------------ hf tokenizer


@pytest.fixture
def word_tokenizer(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, "hello": 1, "world": 2}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    return path


async def test_hf_tokenizer_counts_exactly_from_a_local_file(word_tokenizer, tmp_path):
    tokenizers = Tokenizers(lambda p: tmp_path / p)
    from attorouter.core.context import count_prompt

    spec = f"hf:{word_tokenizer.name}"  # relative paths resolve via the config directory
    assert tokenizers.get(spec).blocking
    assert await count_prompt(tokenizers, spec, (["hello world hello", "world"], 5)) == 4 + 5


def test_missing_tokenizer_file_falls_back_to_estimate_with_one_warning(tmp_path, caplog):
    tokenizers = Tokenizers(lambda p: tmp_path / p)
    with caplog.at_level(logging.WARNING, logger="attorouter.tokens"):
        first = tokenizers.get("hf:nope.json")
        second = tokenizers.get("hf:nope.json")
    assert isinstance(first, EstimateTokenizer) and first is second
    assert len([r for r in caplog.records if "could not load tokenizer" in r.message]) == 1


def test_check_reports_a_missing_tokenizer_file(tmp_path):
    cfg = parse_config(
        """
upstreams:
  - { name: a, type: openai, base_url: 'http://a/v1', max_concurrent: 1, tokenizer: 'hf:missing.json' }
"""
    ).config
    problems = runtime_problems(cfg, lambda p: tmp_path / p)
    assert len(problems) == 1 and "does not exist" in problems[0]

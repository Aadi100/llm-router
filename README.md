# llm-router

One call for any text or vision AI, with automatic fallback. No dependencies (standard library only).

Works with **Gemini, Anthropic Claude, OpenAI, DeepSeek, Groq, OpenRouter, Ollama / vLLM / LM Studio** and any server that speaks the OpenAI chat format.

```python
from llm_router import Router, deepseek, gemini, anthropic

llm = Router([deepseek(), gemini(), anthropic()])      # first one that works wins; keys come from the environment
print(llm("Write 3 titles for a funny cat video"))
data = llm.ask_json("List 5 game genres as a JSON array")
text = llm("What is in this picture?", images=["frame.jpg"])   # text-only providers are skipped automatically
print(llm.last.provider, llm.last.tokens_in, llm.last.tokens_out)
```

## The shape every package in this family accepts

```
llm(prompt, *, system=None, images=None, json=False, max_tokens=None, temperature=None) -> str
```

A `Router`, a single provider, or any function with that signature is a valid `llm`. The sibling packages
(`thumbnail-design`, `video-title-writer`, `video-safety-check`, `clip-moment-finder`, `story-script-writer`) take one and never care which AI is behind it.

## Keys (environment variables)

| Provider | Variable |
|---|---|
| Gemini | `GEMINI_API_KEY` (optional `GEMINI_MODEL`) |
| Anthropic | `ANTHROPIC_API_KEY` (optional `ANTHROPIC_MODEL`) |
| OpenAI | `OPENAI_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| Groq | `GROQ_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Ollama | none (local) |

Keys are read when a call is made, never stored in an object and never put in an error message.

## Logging cost

```python
Router([...], on_reply=lambda r: log(r.provider, r.model, r.tokens_in, r.tokens_out, r.estimated),
               on_error=lambda name, why: log("failed", name, why))
```

## Install

```
pip install git+https://github.com/Aadi100/llm-router
```

## Use it as a Claude Code skill / agent

This repo is also a Claude Code plugin (`.claude-plugin/plugin.json`, `skills/`, `agents/`). For other tools (Cursor, Codex, Gemini CLI)
copy the text of `skills/llm-router/SKILL.md` into their rules file: it is plain instructions with no Claude-only features.

## Tests

```
pip install pytest && pytest
```

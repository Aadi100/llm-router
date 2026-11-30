---
name: llm-router
description: Add provider-independent AI calls (Gemini, Claude, OpenAI, DeepSeek, Groq, OpenRouter, Ollama) with automatic fallback to a Python project. Use when code needs to call an LLM and should not be tied to one vendor, needs a backup provider, vision input, JSON answers, or token/cost logging.
---

# llm-router

Use the `llm_router` package so the project depends on one tiny call shape, not on a vendor SDK.

## Steps
1. Install: `pip install git+https://github.com/Aadi100/llm-router` (or copy `src/llm_router/` into the project; it has no dependencies).
2. Build one router at start-up, cheapest or best provider first:
   `llm = Router([deepseek(), gemini(), anthropic()])`
   Keys come from env vars (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`). Ollama needs none.
3. Call it as a function: `llm(prompt, system=..., images=[path], json=True, max_tokens=...)`. For parsed JSON use `llm.ask_json(prompt)`.
4. Pass `llm` (the callable) into every function that needs AI. Never import a vendor SDK in business code.
5. For cost tracking pass `on_reply=` (gets provider, model, tokens in/out) and `on_error=`.

## Rules
- Never hard-code or print a key. Read keys from the environment only.
- Put the provider with vision support in the list when images are used; text-only providers are skipped for picture questions automatically.
- Always handle `LLMError` (every provider failed) with a non-AI fallback: AI is never the only path.
- Treat every answer as untrusted: validate length and format before using it.

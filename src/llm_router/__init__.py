"""llm-router: one call for any text/vision AI, with automatic fallback.

    from llm_router import Router, gemini, deepseek, anthropic, openai
    llm = Router([deepseek(), gemini()])                 # first one that works wins; keys come from the environment
    text = llm("Write a title for a funny cat video", json=False)

Every other package in this family (thumbnail-design, video-title-writer, ...) only needs a *callable* with this shape, so you can pass a
Router, a single provider, a lambda around your own SDK, or a fake in tests:

    llm(prompt, *, system=None, images=None, json=False, max_tokens=None, temperature=None) -> str
"""
from .core import LLM, Blocked, Reply, Router, LLMError, extract_json
from .providers import Provider, Gemini, OpenAICompat, Anthropic, gemini, deepseek, openai, anthropic, groq, openrouter, ollama

__all__ = ["LLM", "Blocked", "Reply", "Router", "LLMError", "extract_json", "Provider", "Gemini", "OpenAICompat", "Anthropic",
           "gemini", "deepseek", "openai", "anthropic", "groq", "openrouter", "ollama"]
__version__ = "0.1.0"

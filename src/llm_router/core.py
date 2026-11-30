"""The shared types: the LLM call shape, the reply, the error and the Router that tries providers in order."""
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence

# The one shape every package in this family accepts. A plain function with this signature is a valid "llm".
LLM = Callable[..., str]


class LLMError(RuntimeError):
    """Raised when every provider failed. `.errors` lists what each one said (never contains keys)."""

    def __init__(self, message: str, errors: Optional[List[str]] = None):
        super().__init__(message)
        self.errors = errors or []


class Blocked(RuntimeError):
    """The AI service refused to answer because of its own safety filter (Gemini). Router.ask() does not hide it behind a backup provider:
    it is raised as it is, so the caller can treat the content as unsafe."""


@dataclass
class Reply:
    text: str
    provider: str = ""
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    estimated: bool = False          # True when the service did not report usage and we guessed from the text length


def extract_json(text: str) -> Any:
    """Pull the JSON out of an answer, even if the model wrapped it in ```json fences or added a sentence around it."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I).strip()
    try:
        return json.loads(t)
    except ValueError:
        pass
    for open_, close in (("{", "}"), ("[", "]")):
        a, b = t.find(open_), t.rfind(close)
        if 0 <= a < b:
            try:
                return json.loads(t[a:b + 1])
            except ValueError:
                continue
    raise ValueError("no JSON found in the answer")


class Router:
    """Tries each provider in order; the first good answer is returned. Calling it is the same as calling any `llm`.

    providers   : Provider objects (see providers.py) or any callables with the llm shape
    on_reply    : optional function(Reply) called after every good answer - use it to log tokens or cost
    on_error    : optional function(provider_name, message) called after every failure
    """

    def __init__(self, providers: Sequence[Any], on_reply: Optional[Callable[[Reply], None]] = None,
                 on_error: Optional[Callable[[str, str], None]] = None):
        if not providers:
            raise ValueError("Router needs at least one provider")
        self.providers = list(providers)
        self.on_reply, self.on_error = on_reply, on_error
        self.last: Optional[Reply] = None

    def ask(self, prompt: str, *, system: Optional[str] = None, images: Optional[Sequence[Any]] = None, json: bool = False,
            max_tokens: Optional[int] = None, temperature: Optional[float] = None, timeout: int = 60) -> Reply:
        errors: List[str] = []
        for p in self.providers:
            name = getattr(p, "name", getattr(p, "__name__", "llm"))
            if images and not getattr(p, "vision", True):                 # a text-only provider is skipped for picture questions
                errors.append(f"{name}: cannot read pictures")
                continue
            try:
                if hasattr(p, "complete"):
                    reply = p.complete(prompt, system=system, images=images, json=json, max_tokens=max_tokens, temperature=temperature, timeout=timeout)
                else:                                                      # a plain callable
                    reply = Reply(str(p(prompt, system=system, images=images, json=json, max_tokens=max_tokens, temperature=temperature)), provider=name)
            except Blocked:
                raise
            except Exception as e:                                         # one provider failing is normal: try the next
                msg = f"{name}: {str(e)[:160]}"
                errors.append(msg)
                if self.on_error:
                    self.on_error(name, str(e)[:160])
                continue
            if not (reply.text or "").strip():
                errors.append(f"{name}: empty answer")
                continue
            if not (reply.tokens_in or reply.tokens_out):
                reply.tokens_in, reply.tokens_out, reply.estimated = len(prompt) // 4, len(reply.text) // 4, True
            self.last = reply
            if self.on_reply:
                self.on_reply(reply)
            return reply
        raise LLMError("every AI provider failed: " + "; ".join(errors), errors)

    def __call__(self, prompt: str, *, system: Optional[str] = None, images: Optional[Sequence[Any]] = None, json: bool = False,
                 max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> str:
        return self.ask(prompt, system=system, images=images, json=json, max_tokens=max_tokens, temperature=temperature).text

    def ask_json(self, prompt: str, **kw) -> Any:
        """Ask for JSON and return the parsed value (lists and objects both work)."""
        return extract_json(self.ask(prompt, json=True, **kw).text)

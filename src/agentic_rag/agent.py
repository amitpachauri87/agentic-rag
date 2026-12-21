"""Retrieval agent.

The LLM is given a `search_documents` tool and decides for itself:
  * whether retrieval is needed at all (small talk / general questions are answered directly),
  * what query to send (it may rewrite or decompose the user's question),
  * whether to search again with a different query if the first results are insufficient.
It then answers grounded in the retrieved chunks, citing sources as [n].
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .log import get_logger, preview
from .retriever import BM25Store, SearchResult

log = get_logger("agent")

SYSTEM_PROMPT = """You are a helpful assistant with access to a private document knowledge base \
via the `search_documents` tool.

Rules:
- Decide whether the question needs information from the knowledge base. Greetings, small talk \
and generic questions that do not concern the user's documents can be answered directly without \
searching.
- When the question may concern the documents, call `search_documents`. It is a KEYWORD search \
(BM25), so use the distinctive words likely to appear in the text, not a full sentence \
(e.g. "vacation days per year" rather than "how much time off do I get"). For multi-part \
questions you may search several times with different queries.
- If results are irrelevant or empty, retry once with synonyms or related terms before giving up.
- Ground answers in retrieved passages and cite them inline as [n], using the numbers shown in \
the tool output. If the knowledge base does not contain the answer, say so plainly — never \
invent facts or citations.
- Be concise."""

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": (
            "Keyword (BM25) search over the user's ingested documents (PDF, DOCX, text). "
            "Returns the most relevant passages with numbered citations."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords likely to appear in the relevant passage.",
                },
                "k": {
                    "type": "integer",
                    "description": "Number of passages to return (1-10).",
                    "minimum": 1,
                    "maximum": 10,
                },
            },
            "required": ["query"],
        },
    },
}


@dataclass
class Source:
    id: int
    source: str
    page: int | None
    chunk: int | None
    score: float
    text: str


@dataclass
class AgentResult:
    answer: str
    used_retrieval: bool
    model: str | None = None  # model that actually answered (may be a fallback)
    queries: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)


class RetrievalAgent:
    def __init__(
        self,
        store: BM25Store,
        model: str,
        client,
        top_k: int = 4,
        max_steps: int = 4,
        extra_body: dict | None = None,
    ):
        self.client = client  # OpenAI-compatible chat client (OpenRouter)
        self.store = store
        self.model = model
        self.top_k = top_k
        self.max_steps = max_steps
        self.extra_body = extra_body  # provider-specific options, e.g. OpenRouter fallbacks

    def _run_search(self, args: dict, result: AgentResult) -> str:
        query = str(args.get("query", "")).strip()
        k = max(1, min(int(args.get("k") or self.top_k), 10))
        result.queries.append(query)
        hits: list[SearchResult] = self.store.search(query, k=k) if query else []
        if not hits:
            log.info("CONTEXT -> LLM: no passages found for %r", query)
            return "No relevant passages found in the knowledge base."
        lines = []
        for hit in hits:
            meta = hit.document.metadata
            # de-duplicate sources across multiple searches, keep stable numbering
            existing = next(
                (
                    s
                    for s in result.sources
                    if s.source == meta.get("source")
                    and s.page == meta.get("page")
                    and s.chunk == meta.get("chunk")
                ),
                None,
            )
            if existing is None:
                existing = Source(
                    id=len(result.sources) + 1,
                    source=meta.get("source", "unknown"),
                    page=meta.get("page"),
                    chunk=meta.get("chunk"),
                    score=hit.score,
                    text=hit.document.text,
                )
                result.sources.append(existing)
            loc = existing.source + (f" (page {existing.page})" if existing.page else "")
            lines.append(f"[{existing.id}] {loc}\n{hit.document.text}")
        context = "\n\n---\n\n".join(lines)
        log.info(
            "CONTEXT -> LLM: %d passage(s), %d chars (~%d tokens), citations %s",
            len(lines),
            len(context),
            len(context) // 4,
            [line.split("]", 1)[0] + "]" for line in lines],
        )
        log.debug("CONTEXT -> LLM full text:\n%s", context)
        return context

    def ask(self, question: str, history: list[dict] | None = None) -> AgentResult:
        log.info("QUESTION: %s", preview(question, 160))
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": question})
        result = AgentResult(answer="", used_retrieval=False)

        for step in range(self.max_steps + 1):
            # On the final step, force an answer so the loop always terminates.
            tool_choice = "none" if step == self.max_steps else "auto"
            kwargs = {"extra_body": self.extra_body} if self.extra_body else {}
            log.info(
                "LLM call step %d: model=%s, %d message(s), tool_choice=%s",
                step + 1,
                self.model,
                len(messages),
                tool_choice,
            )
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=[SEARCH_TOOL],
                tool_choice=tool_choice,
                temperature=0,
                **kwargs,
            )
            result.model = getattr(resp, "model", None) or self.model
            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []
            if not tool_calls:
                result.answer = (msg.content or "").strip()
                log.info(
                    "LLM answered (model=%s, retrieval=%s): %s",
                    result.model,
                    result.used_retrieval,
                    preview(result.answer, 120),
                )
                return result
            log.info(
                "LLM requested tool(s): %s",
                [f"{tc.function.name}({tc.function.arguments})" for tc in tool_calls],
            )

            result.used_retrieval = True
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                if tc.function.name == "search_documents":
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    output = self._run_search(args, result)
                else:
                    output = f"Unknown tool: {tc.function.name}"
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": output})

        result.answer = result.answer or "I could not produce an answer."
        return result

"""
Resilient Support Agent: Error Handling (Topic 10.2), running on Ollama

Agents fail in loops and edge cases. This agent stops or recovers on its own:

  1. STEP LIMIT          at most MAX_STEPS model calls per task, then a graceful wrap-up.
  2. LOOP DETECTION      the same tool call (same name + same arguments) repeated:
                         2nd time -> a self-correction warning, 3rd time -> blocked and stopped.
  3. RETRIES + BACKOFF   temporary failures (timeouts, outages) are retried with exponential
                         backoff, for tools AND for the model itself.
  4. CIRCUIT BREAKER     a tool that keeps failing is switched off for the rest of the task.
  5. SELF-CORRECTION     every error goes back to the model with a "hint" telling it how to fix
                         its next call (bad arguments, unknown tool, empty reply).
  6. KNOWLEDGE BASE      search_knowledge_base gives the model policy docs to answer from.
  7. FAILURE INJECTION   FailureInjector breaks things on purpose, so we can prove 1-5 work.

Run it:
    pip install -r requirements.txt
    copy .env.example .env      (then paste your OLLAMA_API_KEY into .env)
    python resilient_agent.py "Where is my order ORD-1002?"
    python resilient_agent.py "Where is my order ORD-1002?" --scenario flaky_tool -v
    python resilient_agent.py --scenario loop_bait -v
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx
import ollama


# ---------------------------------------------------------------------------
# Client setup (same as Day 1): Ollama Cloud with an API key, else local Ollama
# ---------------------------------------------------------------------------
def load_dotenv(path: Path = Path(__file__).parent / ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment (real env vars win)."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY")
MODEL = os.environ.get("OLLAMA_MODEL", "gpt-oss:120b" if OLLAMA_API_KEY else "qwen2.5:7b")


def make_client(host: str | None = None) -> ollama.Client:
    if OLLAMA_API_KEY:
        return ollama.Client(host=host or "https://ollama.com",
                             headers={"Authorization": f"Bearer {OLLAMA_API_KEY}"})
    return ollama.Client(host=host)


# ---------------------------------------------------------------------------
# Limits: every number that bounds the agent lives here
# ---------------------------------------------------------------------------
MAX_STEPS = 8               # model calls per task (the step limit)
MAX_TOOL_CALLS = 20         # tool calls per task (bounds parallel calls too)
LOOP_WARN_AT = 2            # identical call seen this many times -> self-correction warning
LOOP_STOP_AT = 3            # identical call seen this many times -> blocked, run stops
RETRY_ATTEMPTS = 3          # tries per tool call / model call for temporary errors
RETRY_BASE_DELAY = 0.5      # seconds; doubles each retry (0.5, 1, 2 ...) plus jitter
CIRCUIT_BREAK_AFTER = 2     # failed tool calls (after retries) before the tool is switched off


# ---------------------------------------------------------------------------
# Error types: the agent treats each kind differently
# ---------------------------------------------------------------------------
class TransientToolError(Exception):
    """Temporary: timeout, rate limit, service down. Retrying may help."""


class ToolInputError(Exception):
    """The model sent bad arguments. Retrying the same call won't help; the model must fix it."""


class ModelUnavailable(Exception):
    """The model could not be reached even after retries."""


# ---------------------------------------------------------------------------
# Knowledge base (stand-in for Bedrock Knowledge Bases / a vector store)
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE = [
    {"id": "KB-101", "title": "Refund policy",
     "text": "Refunds are allowed within 30 days of delivery for any reason. Damaged items can be "
             "refunded up to 90 days after delivery. Refunds go back to the original payment method "
             "within 5 business days."},
    {"id": "KB-102", "title": "Shipping times",
     "text": "Standard shipping takes 3 to 5 business days. Express shipping takes 1 to 2 business days. "
             "Orders in transit can be tracked with the order ID."},
    {"id": "KB-103", "title": "Warranty",
     "text": "Electronics have a 1 year warranty against manufacturing defects. Warranty claims need the "
             "order ID and a short description of the problem."},
    {"id": "KB-104", "title": "Order processing delays",
     "text": "Orders stuck in processing for more than 48 hours should be escalated by creating a "
             "support ticket with high priority. Do not keep checking the status."},
]

STOP_WORDS = {"the", "a", "an", "is", "my", "for", "of", "to", "and", "in", "what", "how", "do", "i", "can"}


def search_knowledge_base(query: str, k: int = 2) -> dict:
    """Return the k passages that share the most words with the query, with IDs to cite."""
    words = {w.strip("?.,!").lower() for w in query.split()} - STOP_WORDS
    scored = []
    for doc in KNOWLEDGE_BASE:
        doc_words = {w.strip("?.,!").lower() for w in (doc["title"] + " " + doc["text"]).split()}
        score = len(words & doc_words)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        # Not an exception: "nothing found" is a normal result. The hint helps the model recover.
        return {"passages": [], "hint": "No matching documents. Try other keywords, e.g. 'refund', "
                                        "'shipping', 'warranty', 'processing delay'."}
    return {"passages": [{"id": d["id"], "title": d["title"], "text": d["text"]} for _, d in scored[:k]]}


# ---------------------------------------------------------------------------
# Business tools
# ---------------------------------------------------------------------------
ORDERS = {
    "ORD-1001": {"item": "Wireless headphones", "status": "delivered", "delivered_days_ago": 12},
    "ORD-1002": {"item": "Laptop stand", "status": "in_transit", "eta_days": 2},
    # Loop bait: this order always says "check again", which tempts a model to call forever.
    "ORD-1003": {"item": "Desk lamp", "status": "processing", "hours_in_processing": 72,
                 "note": "Still processing. Check again for an update."},
}
TICKETS: list[dict] = []


def get_order_status(order_id: str) -> dict:
    order_id = order_id.strip().upper()
    if not order_id.startswith("ORD-") or not order_id[4:].isdigit():
        raise ToolInputError(f"'{order_id}' is not a valid order ID. Format is ORD- plus digits, e.g. ORD-1001.")
    if order_id not in ORDERS:
        raise ToolInputError(f"Order {order_id} does not exist. Ask the customer to confirm the order ID.")
    return {"order_id": order_id, **ORDERS[order_id]}


def create_support_ticket(summary: str, priority: str) -> dict:
    ticket = {"ticket_id": f"TCK-{len(TICKETS) + 1:04d}", "summary": summary, "priority": priority}
    TICKETS.append(ticket)
    return ticket


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOLS = [
    tool("search_knowledge_base", "Search store policy documents (refunds, shipping, warranty, delays).",
         {"query": {"type": "string"}}, ["query"]),
    tool("get_order_status", "Get the current status of an order.",
         {"order_id": {"type": "string", "description": "Format ORD-1234"}}, ["order_id"]),
    tool("create_support_ticket", "Escalate an issue to the human support team.",
         {"summary": {"type": "string"},
          "priority": {"type": "string", "enum": ["low", "medium", "high"]}},
         ["summary", "priority"]),
]
TOOL_FUNCTIONS: dict[str, Callable[..., dict]] = {
    "search_knowledge_base": search_knowledge_base,
    "get_order_status": get_order_status,
    "create_support_ticket": create_support_ticket,
}

SYSTEM_PROMPT = """You are a customer-support agent for an online store.

- Answer policy questions from search_knowledge_base and cite the document ID, e.g. (KB-101).
- Use get_order_status for order questions.
- If a tool returns an "error", read its "hint" and change your next call. Never repeat a call
  that already failed in the same way.
- If a tool is unavailable, do not keep trying it: tell the customer, and create a support
  ticket if the issue needs follow-up.
- If you cannot finish, say clearly what you found and what is still open.
Keep replies short and friendly."""


def validate_args(name: str, args: dict) -> None:
    """Check the model's arguments against the tool schema before running anything."""
    schema = next(t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == name)
    missing = [p for p in schema["required"] if p not in args]
    if missing:
        raise ToolInputError(f"Missing required argument(s): {', '.join(missing)}.")
    unknown = [p for p in args if p not in schema["properties"]]
    if unknown:
        raise ToolInputError(f"Unknown argument(s): {', '.join(unknown)}. "
                             f"Allowed: {', '.join(schema['properties'])}.")
    for key, spec in schema["properties"].items():
        if key in args:
            if spec["type"] == "string" and not isinstance(args[key], str):
                raise ToolInputError(f"'{key}' must be a string.")
            if "enum" in spec and args[key] not in spec["enum"]:
                raise ToolInputError(f"'{key}' must be one of {spec['enum']}, got '{args[key]}'.")


# ---------------------------------------------------------------------------
# Failure injection: break things on purpose to prove the agent recovers
# ---------------------------------------------------------------------------
@dataclass
class FailureInjector:
    flaky: dict[str, int] = field(default_factory=dict)  # tool -> fail this many times, then work
    down: set[str] = field(default_factory=set)           # tool -> always fails
    model_outages: int = 0                                # first N model calls fail

    def before_tool(self, name: str) -> None:
        if name in self.down:
            raise TransientToolError(f"{name}: service unavailable (injected)")
        if self.flaky.get(name, 0) > 0:
            self.flaky[name] -= 1
            raise TransientToolError(f"{name}: request timed out (injected)")

    def before_model(self) -> None:
        if self.model_outages > 0:
            self.model_outages -= 1
            raise ConnectionError("model server unreachable (injected)")


SCENARIOS = {
    "none": lambda: FailureInjector(),
    "flaky_tool": lambda: FailureInjector(flaky={"get_order_status": 2}),     # recovers by retry
    "tool_down": lambda: FailureInjector(down={"get_order_status"}),         # circuit breaker
    "model_outage": lambda: FailureInjector(model_outages=2),                 # model retry
    "model_down": lambda: FailureInjector(model_outages=99),                  # graceful failure
    "loop_bait": lambda: FailureInjector(),   # use with the ORD-1003 task below
}
SCENARIO_TASKS = {"loop_bait": "Has my order ORD-1003 shipped yet? Keep checking until it does."}


# ---------------------------------------------------------------------------
# Result of one task
# ---------------------------------------------------------------------------
@dataclass
class AgentResult:
    status: str        # completed | step_limit | loop_detected | model_error
    answer: str
    steps: int         # model calls used
    tool_calls: int
    trace: list[str]   # what happened, in order: useful to explain a run


@dataclass
class RunState:
    """Everything that belongs to ONE task. A fresh one per run, so runs never leak into each other."""
    messages: list[dict]
    steps: int = 0
    tool_calls: int = 0
    call_counts: Counter = field(default_factory=Counter)
    tool_failures: Counter = field(default_factory=Counter)
    open_circuits: set[str] = field(default_factory=set)
    nudged_empty: bool = False
    trace: list[str] = field(default_factory=list)


RETRYABLE_MODEL_ERRORS = (ConnectionError, TimeoutError, httpx.TransportError)


def is_retryable_model_error(e: Exception) -> bool:
    if isinstance(e, ollama.ResponseError):
        return e.status_code == 429 or e.status_code >= 500   # rate limited / server error
    return isinstance(e, RETRYABLE_MODEL_ERRORS)


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------
class ResilientAgent:
    def __init__(self, client=None, model: str = MODEL, injector: FailureInjector | None = None,
                 sleep: Callable[[float], None] = time.sleep, verbose: bool = False):
        self.client = client or make_client()
        self.model = model
        self.injector = injector or FailureInjector()
        self.sleep = sleep          # tests pass a no-op so retries don't actually wait
        self.verbose = verbose

    def run(self, task: str) -> AgentResult:
        state = RunState(messages=[{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": task}])

        while state.steps < MAX_STEPS:                       # 1. STEP LIMIT
            state.steps += 1
            try:
                message = self._call_model(state, with_tools=True)
            except ModelUnavailable as e:
                # The technical detail goes in the trace; the customer gets a plain message.
                self._log(state, f"model unavailable: {e}")
                return self._finish(state, "model_error",
                                    "Sorry, the assistant is unavailable right now. "
                                    "Please try again in a few minutes.")
            state.messages.append(message)

            calls = message.get("tool_calls") or []
            if not calls:
                text = (message.get("content") or "").strip()
                if not text and not state.nudged_empty:      # 5. SELF-CORRECTION: empty reply
                    state.nudged_empty = True
                    self._log(state, "empty reply -> asking the model to answer")
                    state.messages.append(runtime_note(
                        "Your last reply was empty. Answer the customer now using what you know."))
                    continue
                return self._finish(state, "completed", text or "Sorry, I couldn't produce an answer.")

            loop_hit = self._handle_tool_calls(state, calls)
            if loop_hit:
                return self._wrap_up(state, "loop_detected",
                                     f"You called {loop_hit} with the same arguments {LOOP_STOP_AT} times. "
                                     "Stop calling tools. Tell the customer what you know, and that a "
                                     "person will follow up if needed.")
            if state.tool_calls >= MAX_TOOL_CALLS:
                break

        self._log(state, f"step limit reached ({MAX_STEPS} steps)")
        return self._wrap_up(state, "step_limit",
                             "You have run out of steps. Do not call tools. Using only what you already "
                             "found, give the customer your best answer and say what is still open.")

    # ---- tools ---------------------------------------------------------------
    def _handle_tool_calls(self, state: RunState, calls: list[dict]) -> str | None:
        """Run each call. Returns the tool name if a loop was detected, else None."""
        for i, tc in enumerate(calls):
            name = tc["function"]["name"]
            args = tc["function"].get("arguments") or {}
            state.tool_calls += 1

            # 2. LOOP DETECTION: the same call with the same arguments, again.
            signature = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
            state.call_counts[signature] += 1
            seen = state.call_counts[signature]
            if seen >= LOOP_STOP_AT:
                self._log(state, f"LOOP: {name}{args} seen {seen}x -> blocked, stopping")
                state.messages.append(tool_result(name, {
                    "error": "Blocked: this exact call was repeated too many times (loop detected)."}))
                for skipped in calls[i + 1:]:       # every call still gets an answer
                    state.messages.append(tool_result(skipped["function"]["name"],
                                                      {"error": "Skipped: run stopped (loop detected)."}))
                return name

            payload = self._run_tool(state, name, args)
            if seen == LOOP_WARN_AT:                 # 5. SELF-CORRECTION: loop warning
                self._log(state, f"repeat: {name}{args} seen {seen}x -> warning the model")
                payload["warning"] = ("You already made this exact call and got this result. Calling it "
                                      "again will not change it. Use a different approach or answer now.")
            state.messages.append(tool_result(name, payload))
        return None

    def _run_tool(self, state: RunState, name: str, args) -> dict:
        if name not in TOOL_FUNCTIONS:
            self._log(state, f"unknown tool '{name}' -> hint")
            return {"error": f"Unknown tool '{name}'.",
                    "hint": f"Available tools: {', '.join(TOOL_FUNCTIONS)}."}
        if name in state.open_circuits:                        # 4. CIRCUIT BREAKER (open)
            self._log(state, f"{name} skipped: circuit open")
            return {"error": f"{name} is unavailable for now.",
                    "hint": "Do not call it again. Tell the customer, or create a support ticket."}
        try:
            if isinstance(args, str):            # some models send arguments as a JSON string
                args = json.loads(args)
            validate_args(name, args)
            result = self._with_retries(state, name, lambda: self._invoke(name, args))
            state.tool_failures[name] = 0
            self._log(state, f"{name}{args} -> ok")
            return {"ok": True, "result": result}
        except (ToolInputError, json.JSONDecodeError) as e:    # 5. SELF-CORRECTION: bad input
            self._log(state, f"{name}{args} -> bad input: {e}")
            return {"error": str(e), "hint": "Fix the arguments and call again."}
        except TransientToolError as e:                        # retries used up
            state.tool_failures[name] += 1
            if state.tool_failures[name] >= CIRCUIT_BREAK_AFTER:
                state.open_circuits.add(name)
                self._log(state, f"{name} failed {state.tool_failures[name]}x -> circuit OPEN")
            return {"error": f"{name} is temporarily failing: {e}",
                    "hint": "Don't retry right away. Answer with what you have, or create a support ticket."}
        except Exception as e:   # a bug in a tool must not crash the agent, or leak internals
            self._log(state, f"{name} crashed: {type(e).__name__}: {e}")
            return {"error": f"{name} hit an internal error.", "hint": "Try a different approach."}

    def _invoke(self, name: str, args: dict) -> dict:
        self.injector.before_tool(name)
        return TOOL_FUNCTIONS[name](**args)

    # ---- model ---------------------------------------------------------------
    def _call_model(self, state: RunState, with_tools: bool) -> dict:
        def call():
            self.injector.before_model()
            return self.client.chat(model=self.model, messages=state.messages,
                                    tools=TOOLS if with_tools else None,
                                    options={"temperature": 0})
        try:
            response = self._with_retries(state, "model", call, retryable=is_retryable_model_error)
        except Exception as e:
            raise ModelUnavailable(f"{type(e).__name__}: {e}") from e
        message = response["message"]
        message = dict(message) if isinstance(message, dict) else message.model_dump(exclude_none=True)
        message["role"] = "assistant"
        if message.get("tool_calls"):
            self._log(state, f"step {state.steps}: model -> "
                             + ", ".join(tc["function"]["name"] for tc in message["tool_calls"]))
        return message

    # ---- 3. RETRIES WITH EXPONENTIAL BACKOFF ---------------------------------
    def _with_retries(self, state: RunState, label: str, fn: Callable,
                      retryable: Callable[[Exception], bool] = lambda e: isinstance(e, TransientToolError)):
        for attempt in range(1, RETRY_ATTEMPTS + 1):
            try:
                return fn()
            except Exception as e:
                if not retryable(e) or attempt == RETRY_ATTEMPTS:
                    raise
                delay = RETRY_BASE_DELAY * 2 ** (attempt - 1) * random.uniform(0.8, 1.2)  # jitter
                self._log(state, f"{label} failed ({e}) -> retry {attempt}/{RETRY_ATTEMPTS - 1} in {delay:.1f}s")
                self.sleep(delay)

    # ---- endings -------------------------------------------------------------
    def _wrap_up(self, state: RunState, status: str, instruction: str) -> AgentResult:
        """Graceful stop: one last model call WITHOUT tools, so the customer still gets an answer."""
        state.messages.append(runtime_note(instruction))
        try:
            text = (self._call_model(state, with_tools=False).get("content") or "").strip()
        except ModelUnavailable:
            text = ""
        fallback = ("I'm sorry, I couldn't complete this request automatically. "
                    "I've noted what I found, and a team member will follow up.")
        return self._finish(state, status, text or fallback)

    def _finish(self, state: RunState, status: str, answer: str) -> AgentResult:
        self._log(state, f"finished: {status} after {state.steps} step(s), {state.tool_calls} tool call(s)")
        return AgentResult(status, answer, state.steps, state.tool_calls, state.trace)

    def _log(self, state: RunState, event: str) -> None:
        state.trace.append(event)
        if self.verbose:
            print(f"  [trace] {event}")


def tool_result(name: str, payload: dict) -> dict:
    return {"role": "tool", "tool_name": name, "content": json.dumps(payload, default=str)}


def runtime_note(text: str) -> dict:
    """An instruction from the agent runtime (not the customer), added mid-conversation."""
    return {"role": "user", "content": f"[Agent runtime notice, not from the customer] {text}"}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Resilient agent with failure injection (Ollama)")
    parser.add_argument("task", nargs="?", default=None, help="What the customer asks")
    parser.add_argument("--scenario", choices=list(SCENARIOS), default="none", help="Failure to inject")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("-v", "--verbose", action="store_true", help="Print the trace as it happens")
    args = parser.parse_args()

    task = args.task or SCENARIO_TASKS.get(args.scenario, "What is your refund policy?")
    agent = ResilientAgent(model=args.model, injector=SCENARIOS[args.scenario](), verbose=args.verbose)
    print(f"Task: {task}\nScenario: {args.scenario}   Model: {args.model}\n")
    result = agent.run(task)
    print(f"\nStatus : {result.status}  ({result.steps} steps, {result.tool_calls} tool calls)")
    print(f"Answer : {result.answer}")


if __name__ == "__main__":
    main()

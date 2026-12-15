"""
Support Supervisor Agent: Memory + Human-in-the-Loop (Topic 10.1), running on Ollama

What this agent shows:
  1. CHECKPOINTING STATE: the whole conversation and any pending tool calls are
     saved to disk after every step, so a thread can stop (crash, Ctrl+C,
     waiting on a human) and RESUME later from exactly where it stopped.
  2. LONG-TERM CUSTOMER MEMORY: facts about a customer outlive a single
     conversation. They are kept per customer and recalled by relevance.
  3. INTERRUPTING THE LOOP: when the model asks for a sensitive tool (issue_refund),
     the loop PAUSES before running it.
  4. MANUAL APPROVAL: a human approves or rejects. The refund runs ONLY after
     approval. A rejection goes back to the model as a tool result saying so.

Run it:
    pip install -r requirements.txt
    put OLLAMA_API_KEY=... in a .env file next to this script (see .env.example)
    python support_agent.py --customer C001
    python support_agent.py --customer C001 --thread <id>   # resume a thread

Settings (env vars, .env, or flags):
    OLLAMA_API_KEY  key from ollama.com -> uses Ollama Cloud (https://ollama.com)
    OLLAMA_MODEL    which model (default gpt-oss:120b on cloud, qwen2.5:7b locally)
    OLLAMA_HOST     a local/self-hosted server, used when there is no API key
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import ollama


def load_dotenv(path: Path = Path(__file__).parent / ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment (real env vars win)."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()

OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY")
CLOUD_HOST = "https://ollama.com"
# With an API key we use Ollama Cloud, so default to a cloud model; else a local one.
MODEL = os.environ.get("OLLAMA_MODEL", "gpt-oss:120b" if OLLAMA_API_KEY else "qwen2.5:7b")


def make_client(host: str | None = None) -> ollama.Client:
    """Ollama Cloud if OLLAMA_API_KEY is set, otherwise a local/self-hosted server."""
    if OLLAMA_API_KEY:
        return ollama.Client(host=host or CLOUD_HOST,
                             headers={"Authorization": f"Bearer {OLLAMA_API_KEY}"})
    return ollama.Client(host=host)  # host=None -> OLLAMA_HOST or localhost:11434
MAX_STEPS = 15  # safety cap on model calls for each user message

# Tools that must never run without a human saying yes.
SENSITIVE_TOOLS = {"issue_refund"}

# A stand-in for the order database.
ORDERS = {
    "ORD-1001": {"customer_id": "C001", "item": "Wireless headphones", "amount": 129.99,
                 "status": "delivered", "days_since_delivery": 5},
    "ORD-1002": {"customer_id": "C001", "item": "Phone case", "amount": 19.99,
                 "status": "delivered", "days_since_delivery": 45},
    "ORD-2001": {"customer_id": "C002", "item": "Laptop stand", "amount": 59.00,
                 "status": "in_transit", "days_since_delivery": None},
}

SYSTEM_PROMPT = """You are a customer-support supervisor agent for an online store.

At the start of every conversation, call recall_customer_memory to see what you
already know about this customer, and use it (preferences, past issues).

Before deciding on a refund, call lookup_order to check the order.
Refund policy: refunds are allowed within 30 days of delivery, up to the order amount.
When a refund is justified, call issue_refund. A human supervisor reviews every refund
before it runs. If a refund is rejected, explain this politely to the customer and do
not try the same refund again.

When you learn a lasting fact about the customer (a preference, a recurring problem,
an outcome such as a refund given or refused), save it with save_customer_memory.
Keep replies short and friendly."""


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Build a tool definition in the format Ollama expects (JSON Schema parameters)."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }}


TOOLS = [
    tool("lookup_order", "Look up an order by ID: item, amount, status and days since delivery.",
         {"order_id": {"type": "string", "description": "e.g. ORD-1001"}}, ["order_id"]),
    tool("recall_customer_memory", "Search long-term memory for facts about the current customer.",
         {"query": {"type": "string", "description": "What to look for. Empty string returns the latest facts."}},
         ["query"]),
    tool("save_customer_memory", "Save one lasting fact about the current customer to long-term memory.",
         {"fact": {"type": "string", "description": "One short fact in your own words."}}, ["fact"]),
    tool("issue_refund", "Refund an order. SENSITIVE: a human must approve it before it runs.",
         {"order_id": {"type": "string"},
          "amount": {"type": "number", "description": "Refund amount in USD"},
          "reason": {"type": "string"}},
         ["order_id", "amount", "reason"]),
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path: Path, data) -> None:
    """Write to a temp file first, then swap it in, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 1. CHECKPOINTING: short-term memory, one file per conversation thread
# ---------------------------------------------------------------------------
class Checkpointer:
    def __init__(self, folder: Path):
        self.folder = folder

    def load(self, thread_id: str, customer_id: str) -> dict:
        return read_json(self.folder / f"{thread_id}.json", {
            "thread_id": thread_id,
            "customer_id": customer_id,
            "messages": [],              # the conversation (system prompt is added per call)
            "pending_tool_calls": None,  # set while the loop is interrupted
            "updated_at": now(),
        })

    def save(self, state: dict) -> None:
        state["updated_at"] = now()
        write_json(self.folder / f"{state['thread_id']}.json", state)


# ---------------------------------------------------------------------------
# 2. LONG-TERM MEMORY: facts per customer, shared by all threads
# ---------------------------------------------------------------------------
class CustomerMemory:
    """Facts kept per customer and found by relevance.

    Recall scores facts by how many words they share with the query. A production
    system would use embeddings (e.g. Ollama's `nomic-embed-text`) and a vector store
    for true semantic search, but the flow is the same: save facts, then find the
    relevant ones and give them to the model.
    """

    def __init__(self, path: Path):
        self.path = path

    def save(self, customer_id: str, fact: str) -> str:
        data = read_json(self.path, {})
        facts = data.setdefault(customer_id, [])
        if any(f["fact"].lower() == fact.lower() for f in facts):
            return "Already remembered."
        facts.append({"fact": fact, "saved_at": now()})
        write_json(self.path, data)
        return "Saved."

    def recall(self, customer_id: str, query: str, k: int = 5) -> list[str]:
        facts = read_json(self.path, {}).get(customer_id, [])
        words = set(query.lower().split())
        if not words:
            return [f["fact"] for f in facts[-k:]]
        scored = [(len(words & set(f["fact"].lower().split())), f["fact"]) for f in facts]
        hits = [fact for score, fact in sorted(scored, key=lambda x: -x[0]) if score > 0]
        return hits[:k] or [f["fact"] for f in facts[-k:]]


# ---------------------------------------------------------------------------
# 3 + 4. HUMAN APPROVAL: the function that is called at the interrupt
# ---------------------------------------------------------------------------
Approver = Callable[[dict], "tuple[bool, str]"]


def safe_text(value, limit: int = 300) -> str:
    """Make model-written text safe to show a human: one line, no control characters.

    Without this, the model could put newlines or terminal escape codes in `reason`
    to draw a fake "Amount" line and trick the supervisor into approving.
    """
    text = "".join(ch if ch.isprintable() else " " for ch in str(value))
    return text[:limit] + ("..." if len(text) > limit else "")


def console_approver(call: dict) -> tuple[bool, str]:
    """Ask a human supervisor at the terminal. Returns (approved, reason).

    `call["arguments"]` is already validated, so what is shown is exactly what will run.
    """
    args = call["arguments"]
    print("\n" + "=" * 60)
    print("  APPROVAL NEEDED: the agent wants to run a sensitive action")
    print(f"  Action : {safe_text(call['name'])}")
    print(f"  Order  : {safe_text(args['order_id'])}  ({safe_text(args['item'])})")
    print(f"  Amount : ${args['amount']:.2f}  of ${args['order_amount']:.2f} paid")
    print(f"  Reason : {safe_text(args['reason'])}")
    print("=" * 60)
    answer = input("  Approve? [y/n]: ").strip().lower()
    if answer == "y":
        return True, "approved by supervisor"
    return False, input("  Reason for rejection: ").strip() or "rejected by supervisor"


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------
class SupportAgent:
    def __init__(self, client=None, approver: Approver = console_approver,
                 data_dir: Path | None = None, model: str = MODEL):
        data_dir = data_dir or Path(__file__).parent / "data"
        self.client = client or make_client()
        self.model = model
        self.approver = approver
        self.checkpointer = Checkpointer(data_dir / "checkpoints")
        self.memory = CustomerMemory(data_dir / "customer_memory.json")
        self.refunds_file = data_dir / "refunds_issued.json"
        self.audit_file = data_dir / "approval_audit.jsonl"

    # ---- public entry point ------------------------------------------------
    def chat(self, thread_id: str, customer_id: str, user_text: str | None = None) -> str:
        state = self.checkpointer.load(thread_id, customer_id)

        if state["pending_tool_calls"]:
            # This thread stopped at an interrupt. Finish that step first.
            self._resolve_tool_calls(state)
        elif user_text:
            state["messages"].append({"role": "user", "content": user_text})
            self.checkpointer.save(state)
        else:
            return ""

        return self._run_loop(state)

    def has_pending_approval(self, thread_id: str, customer_id: str) -> bool:
        return bool(self.checkpointer.load(thread_id, customer_id)["pending_tool_calls"])

    # ---- the agent loop ----------------------------------------------------
    def _run_loop(self, state: dict) -> str:
        for _ in range(MAX_STEPS):
            response = self._call_model(state)
            message = to_dict(response["message"])
            message["role"] = "assistant"
            state["messages"].append(message)

            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                # Checkpoint BEFORE running anything. If we stop here (waiting on
                # a human, a crash), the next run picks up these exact calls.
                state["pending_tool_calls"] = [
                    {"name": tc["function"]["name"], "arguments": tc["function"].get("arguments") or {}}
                    for tc in tool_calls
                ]
                self.checkpointer.save(state)
                self._resolve_tool_calls(state)
                continue

            self.checkpointer.save(state)
            text = (message.get("content") or "").strip()
            if response.get("done_reason") == "length":
                return text + "\n[Reply cut off: hit the token limit.]"
            return text

        return "[Stopped: too many steps for one message.]"

    def _call_model(self, state: dict):
        system = {"role": "system",
                  "content": f"{SYSTEM_PROMPT}\n\nCurrent customer ID: {state['customer_id']}"}
        return self.client.chat(
            model=self.model,
            messages=[system, *state["messages"]],
            tools=TOOLS,
            options={"temperature": 0},  # steadier tool use from small local models
        )

    # ---- interrupt + approval + tool execution -----------------------------
    def _resolve_tool_calls(self, state: dict) -> None:
        results = []
        for call in state["pending_tool_calls"]:
            if call["name"] in SENSITIVE_TOOLS:
                # Validate BEFORE asking: a bad request never reaches the human, and the
                # human approves the cleaned, typed values that will actually run.
                try:
                    call = {"name": call["name"],
                            "arguments": self._validate_refund(state["customer_id"], call["arguments"])}
                except (KeyError, TypeError, ValueError) as e:
                    results.append(tool_result(call["name"], {"error": f"Invalid refund request: {e}"}))
                    continue
                # INTERRUPT: the loop stops here until a human decides.
                approved, reason = self.approver(call)
                self._audit(state, call, approved, reason)
                if not approved:
                    results.append(tool_result(call["name"], {
                        "status": "rejected",
                        "reason": reason,
                        "note": "A human supervisor rejected this action. It was NOT performed.",
                    }))
                    continue
            results.append(self._execute(call, state["customer_id"]))

        # One "tool" message per call, in the same order as the calls.
        state["messages"].extend(results)
        state["pending_tool_calls"] = None
        self.checkpointer.save(state)

    def _execute(self, call: dict, customer_id: str) -> dict:
        name, args = call["name"], call["arguments"]
        try:
            if name == "lookup_order":
                order = ORDERS.get(args["order_id"])
                if not order or order["customer_id"] != customer_id:
                    raise ValueError(f"No order {args['order_id']} for this customer.")
                return tool_result(name, {"order_id": args["order_id"], **order})
            if name == "recall_customer_memory":
                return tool_result(name, {"facts": self.memory.recall(customer_id, args.get("query", ""))})
            if name == "save_customer_memory":
                return tool_result(name, {"result": self.memory.save(customer_id, args["fact"])})
            if name == "issue_refund":  # args here are the validated values the human approved
                return tool_result(name, self._issue_refund(
                    customer_id, args["order_id"], args["amount"], args["reason"]))
            raise ValueError(f"Unknown tool: {name}")
        except Exception as e:  # any tool failure goes back to the model as an error
            return tool_result(name, {"error": str(e)})

    def _validate_refund(self, customer_id: str, args: dict) -> dict:
        """Check and normalise refund arguments. Raises ValueError if they're not acceptable."""
        order_id = str(args["order_id"]).strip()
        order = ORDERS.get(order_id)
        if not order or order["customer_id"] != customer_id:
            raise ValueError(f"No order {safe_text(order_id, 40)} for this customer.")
        amount = round(float(args["amount"]), 2)
        if not 0 < amount <= order["amount"]:  # also rejects NaN and infinity
            raise ValueError(f"Amount must be between 0 and {order['amount']}.")
        reason = safe_text(args["reason"]).strip()
        if not reason:
            raise ValueError("A reason is required.")
        return {"order_id": order_id, "amount": amount, "reason": reason,
                "item": order["item"], "order_amount": order["amount"]}

    def _issue_refund(self, customer_id: str, order_id: str, amount: float, reason: str) -> dict:
        """The real action. Only reachable after approval. Re-checks, in case data changed."""
        order = ORDERS.get(order_id)
        if not order or order["customer_id"] != customer_id:
            raise ValueError(f"No order {order_id} for this customer.")
        if amount <= 0 or amount > order["amount"]:
            raise ValueError(f"Amount must be between 0 and {order['amount']}.")
        refunds = read_json(self.refunds_file, [])
        if any(r["order_id"] == order_id for r in refunds):
            raise ValueError(f"Order {order_id} was already refunded.")
        refund = {"refund_id": f"RF-{uuid.uuid4().hex[:8]}", "order_id": order_id,
                  "customer_id": customer_id, "amount": amount, "reason": reason, "at": now()}
        refunds.append(refund)
        write_json(self.refunds_file, refunds)
        return {"status": "refunded", **refund}

    def _audit(self, state: dict, call: dict, approved: bool, reason: str) -> None:
        self.audit_file.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": now(), "thread_id": state["thread_id"],
                                "customer_id": state["customer_id"], "tool": call["name"],
                                "arguments": call["arguments"], "approved": approved,
                                "reason": reason}) + "\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_dict(message) -> dict:
    """Ollama Message object -> plain dict that can be saved as JSON and sent back."""
    return dict(message) if isinstance(message, dict) else message.model_dump(exclude_none=True)


def tool_result(tool_name: str, payload: dict) -> dict:
    return {"role": "tool", "tool_name": tool_name, "content": json.dumps(payload)}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Support agent with memory and refund approval (Ollama)")
    parser.add_argument("--customer", default="C001", help="Customer ID (C001 or C002)")
    parser.add_argument("--thread", default=None, help="Thread ID to resume (default: new thread)")
    parser.add_argument("--model", default=MODEL, help=f"Ollama model (default {MODEL})")
    parser.add_argument("--host", default=None,
                        help="Ollama server URL (default: ollama.com with an API key, else OLLAMA_HOST/localhost)")
    args = parser.parse_args()

    thread_id = args.thread or uuid.uuid4().hex[:8]
    agent = SupportAgent(client=make_client(args.host), model=args.model)
    where = "Ollama Cloud" if OLLAMA_API_KEY else "local Ollama"
    print(f"Thread: {thread_id}   Customer: {args.customer}   Model: {args.model} ({where})   (type 'quit' to exit)")
    print(f"Resume later with: python support_agent.py --customer {args.customer} --thread {thread_id}\n")

    if agent.has_pending_approval(thread_id, args.customer):
        print("[This thread stopped at an approval step. Resuming there.]")
        print(f"Agent: {agent.chat(thread_id, args.customer)}\n")

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"quit", "exit"}:
            break
        if user_text:
            print(f"Agent: {agent.chat(thread_id, args.customer, user_text)}\n")


if __name__ == "__main__":
    main()

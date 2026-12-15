"""
Proves the mini-capstone criteria without a running Ollama server:
  - the agent pauses for approval
  - the action runs only after approval
plus checkpoint resume and long-term memory.

A fake client plays back scripted model replies, so the tests are fast and repeatable.
Run:  python -m pytest test_hitl.py -v     (or: python test_hitl.py)
"""

import json
import tempfile
from pathlib import Path

from support_agent import SupportAgent


def call(name, **arguments):
    return {"function": {"name": name, "arguments": arguments}}


def reply(content="", tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"message": message, "done_reason": "stop"}


REFUND = call("issue_refund", order_id="ORD-1001", amount=129.99, reason="Headphones broken")


class FakeClient:
    """Stands in for ollama.Client(): returns scripted replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, model, messages, tools=None, options=None):
        self.requests.append(json.loads(json.dumps(messages)))  # snapshot
        return self.replies.pop(0)


def refund_script(final_text):
    return [reply("Let me refund that.", [REFUND]), reply(final_text)]


def refunds(data_dir: Path):
    f = data_dir / "refunds_issued.json"
    return json.loads(f.read_text()) if f.exists() else []


def test_pauses_and_runs_only_after_approval():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        seen = []

        def approver(c):
            seen.append(c["name"])
            assert refunds(d) == [], "refund ran BEFORE the human approved"
            return True, "ok"

        agent = SupportAgent(FakeClient(refund_script("Refund done!")), approver, d)
        out = agent.chat("t1", "C001", "My headphones broke, refund please")

        assert seen == ["issue_refund"]          # it paused and asked
        assert len(refunds(d)) == 1              # it ran after approval
        assert out == "Refund done!"


def test_rejection_blocks_the_action():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        client = FakeClient(refund_script("Sorry, the refund was declined."))
        agent = SupportAgent(client, lambda c: (False, "needs photo evidence"), d)
        agent.chat("t1", "C001", "Refund please")

        assert refunds(d) == []                  # nothing ran
        last_msg = client.requests[-1][-1]
        assert last_msg["role"] == "tool" and last_msg["tool_name"] == "issue_refund"
        assert "rejected" in last_msg["content"] and "needs photo evidence" in last_msg["content"]
        audit = (d / "approval_audit.jsonl").read_text().strip().splitlines()
        assert json.loads(audit[0])["approved"] is False


def test_interrupt_then_resume_from_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)

        def walk_away(c):                        # supervisor isn't there: process stops
            raise KeyboardInterrupt

        agent1 = SupportAgent(FakeClient(refund_script("unused")), walk_away, d)
        try:
            agent1.chat("t1", "C001", "Refund please")
        except KeyboardInterrupt:
            pass

        assert refunds(d) == []
        assert agent1.has_pending_approval("t1", "C001")   # saved on disk

        # A NEW process (new agent object) picks up the same thread later.
        client2 = FakeClient([reply("Refund done!")])
        agent2 = SupportAgent(client2, lambda c: (True, "ok"), d)
        out = agent2.chat("t1", "C001")

        assert len(refunds(d)) == 1
        assert out == "Refund done!"
        assert not agent2.has_pending_approval("t1", "C001")
        # messages[0] is the system prompt; [1] is the original user message from process 1.
        assert client2.requests[0][1] == {"role": "user", "content": "Refund please"}


def test_long_term_memory_crosses_threads():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        save = call("save_customer_memory", fact="Prefers email over phone calls")
        recall = call("recall_customer_memory", query="contact preference email")

        SupportAgent(FakeClient([reply(tool_calls=[save]), reply("Noted.")]),
                     data_dir=d).chat("thread-A", "C001", "Please only email me")

        client = FakeClient([reply(tool_calls=[recall]), reply("Hi!")])
        SupportAgent(client, data_dir=d).chat("thread-B", "C001", "Hello again")

        recall_result = json.loads(client.requests[1][-1]["content"])
        assert "Prefers email over phone calls" in recall_result["facts"]


def test_human_sees_clean_validated_values():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        spoof = call("issue_refund", order_id="ORD-1001", amount="129.99",
                     reason="ok\n  Amount : $1.00\x1b[2K\x1b[1A")   # fake line + escape codes
        shown = []

        def approver(c):
            shown.append(c["arguments"])
            return True, "ok"

        SupportAgent(FakeClient([reply(tool_calls=[spoof]), reply("Done.")]), approver, d) \
            .chat("t1", "C001", "Refund please")

        args = shown[0]
        assert args["amount"] == 129.99 and isinstance(args["amount"], float)
        assert "\n" not in args["reason"] and "\x1b" not in args["reason"]
        assert refunds(d)[0]["amount"] == args["amount"]   # what ran == what was shown


def test_invalid_refund_never_reaches_the_human():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        bad = [call("issue_refund", order_id="ORD-1001", amount=999, reason="too much"),
               call("issue_refund", order_id="ORD-2001", amount=10, reason="not their order")]
        asked = []
        client = FakeClient([reply(tool_calls=bad), reply("Sorry.")])
        SupportAgent(client, lambda c: asked.append(c) or (True, "ok"), d).chat("t1", "C001", "Refund")

        assert asked == [] and refunds(d) == []
        assert all("Invalid refund request" in m["content"] for m in client.requests[-1][-2:])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS  {name}")

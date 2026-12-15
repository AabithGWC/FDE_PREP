"""
Proves the mini-capstone criteria without a model or an API key:
  - step limit enforced
  - errors handled gracefully (retry, circuit breaker, self-correction, model outage, crashes)
plus loop detection and knowledge-base search.

Run:  python -m pytest test_error_handling.py -v     (or: python test_error_handling.py)
"""

import json

import resilient_agent as ra
from fakes import FakeClient, call, reply
from resilient_agent import FailureInjector, ResilientAgent


def make_agent(client, injector=None):
    sleeps = []
    agent = ResilientAgent(client=client, injector=injector, sleep=sleeps.append)
    return agent, sleeps


def tool_payloads(client, request_index=-1):
    """The tool results the model saw in a given request."""
    messages, _ = client.requests[request_index]
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


# ---- Step limit -------------------------------------------------------------
def test_step_limit_is_enforced_and_ends_gracefully():
    counter = iter(range(100))

    def always_another_search(messages, tools):
        if tools is None:  # the wrap-up call has no tools
            return reply("Here's what I found so far: refunds are allowed within 30 days (KB-101).")
        return reply("", call("search_knowledge_base", query=f"refund detail {next(counter)}"))

    client = FakeClient([], then=always_another_search)
    agent, _ = make_agent(client)
    result = agent.run("Tell me everything about refunds")

    assert result.status == "step_limit"
    assert result.steps == ra.MAX_STEPS                       # never more model calls with tools
    assert sum(1 for _, tools in client.requests if tools) == ra.MAX_STEPS
    assert client.requests[-1][1] is False                    # final wrap-up had NO tools
    assert "KB-101" in result.answer                          # customer still got an answer


def test_wrap_up_falls_back_if_model_fails_at_the_end():
    def search_then_die(messages, tools):
        if tools is None:
            raise ConnectionError("down")
        return reply("", call("search_knowledge_base", query=f"q{len(messages)}"))

    agent, _ = make_agent(FakeClient([], then=search_then_die))
    result = agent.run("refunds?")
    assert result.status == "step_limit"
    assert "team member will follow up" in result.answer


# ---- Loop detection ---------------------------------------------------------
def test_loop_is_warned_then_stopped():
    same = call("get_order_status", order_id="ORD-1003")
    client = FakeClient([reply("", same), reply("", same), reply("", same),
                         reply("Your order is still processing; our team will follow up.")])
    agent, _ = make_agent(client)
    result = agent.run("Keep checking ORD-1003")

    assert result.status == "loop_detected"
    assert result.steps == 3
    second = tool_payloads(client, 2)[-1]                      # what the model saw after call #2
    assert "warning" in second                                 # self-correction nudge
    assert any("LOOP" in t for t in result.trace)
    assert "still processing" in result.answer


# ---- Retries, circuit breaker, model outages --------------------------------
def test_flaky_tool_recovers_with_retries():
    client = FakeClient([reply("", call("get_order_status", order_id="ORD-1002")),
                         reply("Your laptop stand arrives in 2 days.")])
    agent, sleeps = make_agent(client, FailureInjector(flaky={"get_order_status": 2}))
    result = agent.run("Where is ORD-1002?")

    assert result.status == "completed"
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]          # exponential backoff
    assert tool_payloads(client)[0]["ok"] is True


def test_tool_down_opens_circuit_and_agent_still_answers():
    status = call("get_order_status", order_id="ORD-1002")
    client = FakeClient([reply("", status),
                         reply("", call("get_order_status", order_id="ORD-1001")),
                         reply("", call("get_order_status", order_id="ORD-1002")),
                         reply("Order lookup is down right now; I've noted your request.")])
    injector = FailureInjector(down={"get_order_status"})
    agent, sleeps = make_agent(client, injector)
    result = agent.run("Where are my orders?")

    assert result.status == "completed"
    payloads = tool_payloads(client)
    assert "temporarily failing" in payloads[0]["error"]
    assert "temporarily failing" in payloads[1]["error"]
    assert "unavailable for now" in payloads[2]["error"]       # circuit open: not even tried
    assert len(sleeps) == 2 * (ra.RETRY_ATTEMPTS - 1)          # no retries once the circuit is open


def test_model_outage_recovers_with_retries():
    client = FakeClient([reply("Refunds are allowed within 30 days.")])
    agent, sleeps = make_agent(client, FailureInjector(model_outages=2))
    result = agent.run("refund policy?")
    assert result.status == "completed" and len(sleeps) == 2


def test_model_down_fails_gracefully_without_crashing():
    agent, _ = make_agent(FakeClient([]), FailureInjector(model_outages=99))
    result = agent.run("refund policy?")
    assert result.status == "model_error"
    assert "try again" in result.answer
    assert "ConnectionError" not in result.answer               # no internals shown to customer


def test_non_retryable_model_error_is_not_retried():
    import ollama
    client = FakeClient([ollama.ResponseError("unauthorized", 401)])
    agent, sleeps = make_agent(client)
    result = agent.run("hi")
    assert result.status == "model_error" and sleeps == []      # a bad key won't fix itself


# ---- Self-correction --------------------------------------------------------
def test_bad_arguments_get_a_hint_and_the_model_fixes_them():
    client = FakeClient([reply("", call("get_order_status", order_id="1002")),
                         reply("", call("get_order_status", order_id="ORD-1002")),
                         reply("Arriving in 2 days.")])
    agent, _ = make_agent(client)
    result = agent.run("Where is order 1002?")

    first, second = tool_payloads(client)
    assert "not a valid order ID" in first["error"] and "hint" in first
    assert second["ok"] is True
    assert result.status == "completed"


def test_unknown_tool_and_bad_enum_get_hints():
    client = FakeClient([reply("", call("refund_order", order_id="ORD-1001"),
                               call("create_support_ticket", summary="x", priority="urgent")),
                         reply("Done.")])
    agent, _ = make_agent(client)
    agent.run("help")
    unknown, bad_enum = tool_payloads(client)
    assert "Available tools" in unknown["hint"]
    assert "must be one of" in bad_enum["error"]


def test_empty_reply_gets_one_nudge():
    client = FakeClient([reply(""), reply("Refunds are allowed within 30 days.")])
    agent, _ = make_agent(client)
    result = agent.run("refunds?")
    assert result.status == "completed" and result.steps == 2


def test_crashing_tool_does_not_crash_the_agent():
    original = ra.TOOL_FUNCTIONS["search_knowledge_base"]
    ra.TOOL_FUNCTIONS["search_knowledge_base"] = lambda query: 1 / 0
    try:
        client = FakeClient([reply("", call("search_knowledge_base", query="refund")),
                             reply("Sorry, I couldn't look that up.")])
        agent, _ = make_agent(client)
        result = agent.run("refunds?")
        payload = tool_payloads(client)[0]
        assert result.status == "completed"
        assert "internal error" in payload["error"] and "ZeroDivision" not in payload["error"]
    finally:
        ra.TOOL_FUNCTIONS["search_knowledge_base"] = original


# ---- Knowledge base ---------------------------------------------------------
def test_knowledge_base_finds_relevant_passage():
    hits = ra.search_knowledge_base("how long do refunds take")["passages"]
    assert hits[0]["id"] == "KB-101"
    assert ra.search_knowledge_base("pizza toppings")["passages"] == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS  {name}")

"""
Inject each failure and watch the agent stop or recover. Runs offline with a scripted model,
so every run is the same and needs no API key.

    python demo_failures.py
"""

from fakes import FakeClient, call, reply
from resilient_agent import FailureInjector, ResilientAgent

ORDER_1002 = call("get_order_status", order_id="ORD-1002")


def endless_searches():
    n = iter(range(100))
    return lambda messages, tools: (
        reply("Refunds are allowed within 30 days (KB-101); I couldn't check the rest in time.")
        if tools is None else reply("", call("search_knowledge_base", query=f"refund detail {next(n)}")))


DEMOS = [
    ("1. Flaky tool: times out twice, then works", "Where is ORD-1002?",
     FailureInjector(flaky={"get_order_status": 2}),
     [reply("", ORDER_1002), reply("Your laptop stand arrives in 2 days.")], None),

    ("2. Tool down: circuit breaker switches it off", "Where is ORD-1002?",
     FailureInjector(down={"get_order_status"}),
     [reply("", ORDER_1002), reply("", call("get_order_status", order_id="ORD-1001")),
      reply("", ORDER_1002),
      reply("Order lookup is down. I've opened ticket TCK-0001 so the team can update you.")], None),

    ("3. Model outage: model unreachable twice, then back", "What is the refund policy?",
     FailureInjector(model_outages=2),
     [reply("Refunds are allowed within 30 days of delivery (KB-101).")], None),

    ("4. Model down: never comes back", "What is the refund policy?",
     FailureInjector(model_outages=99), [], None),

    ("5. Bad arguments: model fixes them from the hint", "Where is order 1002?",
     FailureInjector(),
     [reply("", call("get_order_status", order_id="1002")), reply("", ORDER_1002),
      reply("Arriving in 2 days.")], None),

    ("6. Infinite loop: same call again and again", "Keep checking ORD-1003",
     FailureInjector(),
     [reply("", call("get_order_status", order_id="ORD-1003"))] * 3
     + [reply("ORD-1003 is still processing after 72 hours; a person will follow up.")], None),

    ("7. Never finishes: step limit", "Tell me everything about refunds",
     FailureInjector(), [], endless_searches()),
]

if __name__ == "__main__":
    for title, task, injector, script, then in DEMOS:
        print("=" * 72)
        print(title)
        print(f"Task: {task}")
        agent = ResilientAgent(client=FakeClient(script, then), injector=injector,
                               sleep=lambda s: None, verbose=True)
        result = agent.run(task)
        print(f"-> status={result.status}  steps={result.steps}  tool_calls={result.tool_calls}")
        print(f"-> answer: {result.answer}\n")

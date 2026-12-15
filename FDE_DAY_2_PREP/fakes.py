"""A scripted stand-in for ollama.Client, so tests and the demo run without a model or a key."""

import json


def call(name, **arguments):
    return {"function": {"name": name, "arguments": arguments}}


def reply(content="", *tool_calls):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = list(tool_calls)
    return {"message": message, "done_reason": "stop"}


class FakeClient:
    """Plays back a script. Each item is a reply dict, an Exception to raise, or a function
    of (messages, tools) that returns a reply. When the script runs out, `then` is used."""

    def __init__(self, script, then=None):
        self.script = list(script)
        self.then = then
        self.requests = []   # (messages snapshot, tools_given) for each call

    def chat(self, model, messages, tools=None, options=None):
        self.requests.append((json.loads(json.dumps(messages)), tools is not None))
        item = self.script.pop(0) if self.script else self.then
        if item is None:
            raise AssertionError("FakeClient script ran out")
        if isinstance(item, Exception):
            raise item
        return item(messages, tools) if callable(item) else item

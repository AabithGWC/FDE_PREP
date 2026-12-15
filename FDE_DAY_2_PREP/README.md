# FDE Day 2 Prep: Error Handling & Bedrock AgentCore (Topic 10.2)

A support agent that **stops or recovers on its own** when things go wrong: loops, outages, bad tool calls, runaway tasks. It runs on **Ollama Cloud**, like Day 1.

| File | What it is |
|---|---|
| `resilient_agent.py` | The agent: limits, loop detection, retries, circuit breaker, self-correction, knowledge base, failure injection |
| `test_error_handling.py` | 13 tests proving the capstone criteria. They use a fake model: no key, same result every time. |
| `demo_failures.py` | **Build step:** injects 7 failures one by one and prints what the agent did |
| `fakes.py` | The scripted fake model used by the tests and the demo |
| `agentcore_app.py` | Optional: the same agent hosted on Amazon Bedrock AgentCore Runtime (managed agent) |

## Run

```bash
pip install -r requirements.txt
python test_error_handling.py              # proves the criteria
python demo_failures.py                    # watch each failure get handled

copy .env.example .env                     # paste your OLLAMA_API_KEY
python resilient_agent.py "What is your refund policy?"
python resilient_agent.py "Where is my order ORD-1002?" --scenario flaky_tool -v
python resilient_agent.py --scenario tool_down -v "Where is ORD-1002?"
python resilient_agent.py --scenario loop_bait -v
```

Scenarios: `none`, `flaky_tool`, `tool_down`, `model_outage`, `model_down`, `loop_bait`. `-v` prints the trace live.

## How it works

```
task ─► step < MAX_STEPS? ──no──► WRAP-UP: one last call WITHOUT tools ─► status=step_limit
              │yes
              ▼
        call model  (retry + backoff on outage; still failing ─► status=model_error, polite message)
              │
     no tool calls? ─► empty? nudge once ─► else status=completed
              │
     for each tool call:
        same call seen 3x? ─► BLOCK ─► WRAP-UP ─► status=loop_detected
        unknown tool / bad args ─► error + "hint" (model self-corrects)
        circuit open? ─► "unavailable, don't call again"
        run tool (retry + backoff on temporary errors)
            fails after retries ─► count it; 2 failures ─► circuit OPEN
        same call seen 2x? ─► add "warning" to the result
              │
              └─► results back to model, next step
```

## Results (from `demo_failures.py`)

| Injected failure | What the agent did | Status |
|---|---|---|
| Tool times out twice | Retried with backoff (≈0.5s, 1s), third try worked | completed |
| Tool always down | Failed twice after retries → circuit opened → third call skipped instantly → model told the customer and offered a ticket | completed |
| Model unreachable twice | Retried the model call, then carried on | completed |
| Model never comes back | Stopped cleanly with a polite message; the error detail went to the trace only | model_error |
| Bad order ID `1002` | Error + hint "Format is ORD- plus digits" → model retried with `ORD-1002` | completed |
| Same call repeated | 2nd time: warning. 3rd time: blocked, then a wrap-up answer | loop_detected |
| Never stops searching | Stopped at 8 steps, then a wrap-up answer from what it had | step_limit |

## The 4 Learn topics, mapped to the code

| Concept | Where | In one line |
|---|---|---|
| **Detecting infinite loops** | `_handle_tool_calls`: `signature`, `call_counts`, `LOOP_WARN_AT`/`LOOP_STOP_AT`; plus `MAX_STEPS` | A call's signature is its name + arguments (sorted JSON). The same signature again means no progress: warn, then block. The step limit catches loops that vary their arguments. |
| **Self-correction prompts** | Every `"hint"` in `_run_tool`, the loop `"warning"`, the empty-reply nudge, `runtime_note`, `SYSTEM_PROMPT` | Errors are written for the model: what went wrong *and* what to do next. The model fixes its own call on the next step. |
| **Managed agents** | `agentcore_app.py` | AgentCore Runtime hosts the agent (scaling, isolated sessions, logs). Our guards stay in our code. Bedrock Agents (the older managed product) has its own built-in iteration limit. |
| **Knowledge base integration** | `KNOWLEDGE_BASE`, `search_knowledge_base` | The model looks up policy and cites doc IDs (KB-101). "No match" returns a hint, not an error. In production: Bedrock Knowledge Bases (`Retrieve` API) or a vector store. Same tool, different inside. |

## Design choices (and why)

1. **Three kinds of error, handled differently.** `TransientToolError` (timeout, outage) → retry. `ToolInputError` (model's fault) → no retry, send a hint back. Anything else (a bug) → caught, logged, and a generic message so internals don't leak. Retrying a bad argument just wastes calls.
2. **Exponential backoff with jitter.** Waits of 0.5s, 1s, 2s… so we don't hammer a struggling service. The ±20% jitter stops many agents retrying at the same instant.
3. **Only retry what can succeed.** For the model: connection errors, timeouts, HTTP 429 and 5xx. A 401 (bad key) or 400 fails at once (`test_non_retryable_model_error_is_not_retried`).
4. **Circuit breaker.** After 2 failed calls (each already retried), the tool is off for the task. Without this, a dead tool costs 3 tries × every call the model makes.
5. **Loop detection by signature, plus a step limit.** The signature catches exact repeats early and cheaply. The step limit is the backstop for loops that change their arguments each time (`test_step_limit_is_enforced_and_ends_gracefully`).
6. **Warn before blocking.** A second identical call might be reasonable, so the model gets a warning first and a chance to change course. The third time is blocked.
7. **Graceful stop = a wrap-up call without tools.** On step limit or loop, the model is told to answer from what it has. With no tools offered, it can't loop again. If even that fails, a fixed fallback message is used, so the customer always gets an answer.
8. **Every tool call gets a result**, even blocked or skipped ones, so the conversation stays well-formed.
9. **Runtime notes are labelled.** `[Agent runtime notice, not from the customer]` keeps our instructions apart from what the customer said.
10. **All limits in one block at the top.** Easy to find, explain and tune.
11. **A `RunState` per task.** Counters and circuits reset per run. One agent object can serve many requests (needed on AgentCore) without one user's failures affecting another's.
12. **`status` on every result.** `completed / step_limit / loop_detected / model_error` means callers and dashboards can count stops, not just read answers.
13. **Failure injection lives beside the code, off by default.** The same paths that handle injected failures handle real ones. Tests pass a no-op `sleep`, so retries don't slow them down.

## Likely questions

- **Why `MAX_STEPS = 8`?** Enough for search → lookup → fix → answer, with room for a retry. Tune it from real traces: the right value is a little above what successful runs use.
- **Step limit vs loop detection?** Loop detection catches *the same* call repeated (cheap, early). The step limit catches *everything else* that doesn't end (arguments that keep changing, endless research).
- **Why not retry forever?** Cost and latency. After 3 tries the problem is probably not temporary, so tell the customer and escalate.
- **What does the customer see when the model is down?** A plain "try again in a few minutes". The `ConnectionError` details stay in `trace` (`test_model_down_fails_gracefully_without_crashing`).
- **How does the model "self-correct"?** It doesn't need special training. The error result tells it exactly what was wrong and what format is expected, so the next call is fixed (`test_bad_arguments_get_a_hint_and_the_model_fixes_them`).
- **Where does AgentCore fit?** It's the *hosting* layer: Runtime (run + scale + session isolation), Gateway (turn APIs into tools), Memory, Identity, Observability. It doesn't decide when *your* agent should stop. That's still our code.
- **Extensions:** a time/cost budget per task, detecting the same *error* repeating (not just the same call), sending `step_limit`/`loop_detected` counts to CloudWatch, and a real vector-store knowledge base.

# FDE Day 1 Prep: Memory & Human-in-the-Loop (Topic 10.1)

A support supervisor agent that **remembers customers** and **asks a human before giving a refund**. It runs on a local model through **Ollama**.

| File | What it is |
|---|---|
| `support_agent.py` | The agent (one file, about 350 lines) |
| `test_hitl.py` | Tests for the capstone criteria. They use a fake client, so they need no Ollama server. |
| `data/` | Created when you run it: checkpoints, customer memory, refunds, approval audit log |

## Run

```bash
pip install -r requirements.txt
python test_hitl.py                        # proves the criteria, no server needed

# Ollama Cloud (API key from ollama.com)
copy .env.example .env                     # then paste your key into .env
python support_agent.py --customer C001    # uses https://ollama.com, model gpt-oss:120b
python support_agent.py --customer C001 --model qwen3-coder:480b
```

With `OLLAMA_API_KEY` set (in `.env` or the environment), the client sends `Authorization: Bearer <key>` to `https://ollama.com`. Without a key it falls back to a local server (`OLLAMA_HOST`, or `localhost:11434`) with `qwen2.5:7b`. `.env` is git-ignored, so the key stays out of the repo.

Try: *"Hi, my order ORD-1001 headphones stopped working, I want a refund. Also please only contact me by email."*
Then *ORD-1002* (45 days old, so outside policy). To test resume, start a refund, press Ctrl+C at the approval prompt, and rerun with `--thread <id>`.

## How it works

```
user msg ─► save checkpoint ─► model (ollama.chat) ─► message.tool_calls?
                                   │
     no tool calls: reply ◄────────┤
                                   └─ yes ─► save checkpoint WITH pending calls
                                                     │
                                  for each call:     ▼
                                  safe tool ───────► run it
                                  issue_refund ────► INTERRUPT ─► human y/n
                                                        ├─ yes ─► run refund
                                                        └─ no  ─► "rejected" result, NOT run
                                                     │
                                  one {"role":"tool"} msg per call ─► save ─► back to model
```

## The 4 Learn topics, mapped to the code

| Concept | Where | In one line |
|---|---|---|
| **Checkpointing state** | `Checkpointer`, `checkpointer.save()` calls | The whole thread (messages + pending tool calls) is written to `data/checkpoints/<thread>.json` after every step, so any process can resume it. |
| **Long-term semantic memory** | `CustomerMemory` and the `recall_/save_customer_memory` tools | Facts are stored per customer, not per thread, so they carry across conversations. Recall ranks facts by relevance. |
| **Interrupting a graph** | `_run_loop` → `message.tool_calls` → `_resolve_tool_calls` | The loop stops before a sensitive tool runs. Pending calls are saved first, so the pause survives a restart. |
| **Manual approval** | `console_approver`, `SENSITIVE_TOOLS`, `_audit` | A human returns (approved, reason). Only `True` reaches `_issue_refund`. Every decision is logged to `approval_audit.jsonl`. |

## Design choices (and why)

1. **Hand-written agent loop.** We need one place in the code where we decide whether a tool call runs. Owning the loop gives us that place.
2. **Checkpoint before running tools.** If the process dies while waiting for a human, `pending_tool_calls` is on disk. On restart, `chat()` sees it and finishes that step before taking new input.
3. **A rejection still sends a tool result.** The model gets `{"status": "rejected", ...}` as the tool's answer, so it knows the action did *not* happen and can tell the customer honestly. With no result, it might assume the refund went through.
4. **One `role: "tool"` message per call, in call order, with `tool_name`.** That's how Ollama links results to calls (Ollama tool calls have no IDs).
5. **Block-list of sensitive tools in code, not in the prompt.** The prompt *tells* the model a human reviews refunds, but enforcement is in Python. A prompt is not a security control, and that matters even more with small local models.
6. **Validate before asking, and show the human exactly what will run.** `_validate_refund` checks ownership and the amount cap, converts the amount to a number and cleans the reason *before* the approval prompt. A bad request never reaches the human. The prompt shows the cleaned values, and those same values are what run. `safe_text` strips newlines and terminal escape codes, so model-written text can't draw a fake "Amount" line on the approval screen (a prompt-injection trick). `_issue_refund` checks again afterwards and blocks duplicates.
7. **System prompt added on every call, not stored.** The checkpoint holds only the conversation, so changing the prompt doesn't require rewriting old threads.
8. **`temperature: 0`.** Small local models call tools more reliably when they're deterministic.
9. **Tool errors are caught and returned** (`{"error": ...}`), so a bad argument doesn't crash the loop. The model can read the error and correct itself.
10. **Atomic writes (`write_json`).** Write to a `.tmp` file, then `replace()`. A crash mid-write can't corrupt a checkpoint.

## Likely questions

- **Where exactly does it pause?** In `_resolve_tool_calls`, at `self.approver(call)`. Nothing below that line runs for a refund until it returns `True`.
- **Proof the action only runs after approval?** `test_pauses_and_runs_only_after_approval`: inside the approver, the test asserts no refund exists yet. `test_rejection_blocks_the_action` asserts none is ever created.
- **What if the supervisor approves hours later?** `test_interrupt_then_resume_from_checkpoint`: process 1 dies at the prompt, and process 2 (a new object) resumes the same thread from disk.
- **Short-term vs long-term memory?** Short-term = the checkpointed message list of *one thread*. Long-term = customer facts shared by *all threads*.
- **Why isn't recall real "semantic" search?** Word overlap keeps it dependency-free. In production, embed each fact with `ollama.embed(model="nomic-embed-text", input=fact)`, store the vectors (Chroma, pgvector), and recall by cosine similarity. The tool interface stays the same.
- **What if the model skips the tool and just says "refund done"?** Nothing happens: no money moves, because only the code path through approval can create a refund. Smaller models do this more often, which is why the prompt tells it to call `lookup_order` and `issue_refund`.
- **Safe tools re-run on resume?** Safe tools before the interrupted call can run again. That's OK because they're read-only or idempotent (memory dedups, and the refund checks for duplicates). For non-idempotent tools, store each result in the checkpoint as it completes.
- **How does this compare to LangGraph?** `Checkpointer` ≈ `MemorySaver`/`SqliteSaver`, `thread_id` ≈ `config["configurable"]["thread_id"]`, the approver pause ≈ `interrupt()`, resuming via `chat()` ≈ `Command(resume=...)`, `CustomerMemory` ≈ the `Store` API. LangGraph also works with Ollama through `langchain-ollama`'s `ChatOllama`.
- **Extensions:** let the approver *edit* the amount, approve async (Slack button → write decision → resume thread), store checkpoints in SQLite/Postgres, add a time-to-approve SLA.

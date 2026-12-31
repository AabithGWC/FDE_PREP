# FDE Day 4 Prep: OmniGuard (Secure, Role-Aware Assistant)

A small prototype of an internal assistant. It answers from documents and a database, and **what it can see depends on who is asking**. Plain Python, no Docker or servers.

| File | What it is |
|---|---|
| `omniguard.py` | The assistant, in one file |
| `data.py` | Fictional documents, tables, users and the access rules |
| `test_omniguard.py` | 50 offline tests, most of them attacks |

## Run

```bash
pip install -r requirements.txt
python -m pytest -q

# No key needed: ask the same question as all four users
python omniguard.py --offline --compare "What is the average salary?"

# With a real model on Ollama Cloud
copy .env.example .env                 # then paste your key into .env
python omniguard.py --user harish
```

Users: `asha` (admin), `harish` (hr), `farah` (finance), `esha` (employee).

`--offline` uses a fake model with a few canned queries. It is there to show the security, not the quality of answers.

## How it works

```
question + token
   │
   ▼
read_token ──► role          bad token: refuse
   ▼
is_injection                 attack wording: refuse
   ▼
search (this role's documents only)     model writes SQL ─► run_sql (SQLite refuses hidden columns)
   └──────────────┬──────────────────────────────┘
                  ▼
             mask PII ─► model answers ─► link check, mask again ─► audit ─► answer
```

## Concept to code

| Concept | Where |
|---|---|
| Role from a signed token | `login`, `read_token` |
| Filter before search | first line of `search` |
| Least-privilege database access | `authorize` inside `open_database`, `SQL_ACCESS` |
| PII masking by role | `mask`, `PII_VISIBLE` |
| Prompt injection checks | `is_injection`, used on questions and on documents |
| Output guardrail | `unsafe_output`, then `mask` |
| Fail closed | the `try` / `except` in `ask` |
| Audit without raw PII | `write_audit`, `mask(question, set())` |

## Questions to be ready for

**Why not just tell the model "don't show salaries to employees"?**
A prompt is a request, and an attacker can talk the model out of it. Here the data never reaches the model, so there is nothing to leak.

**Why filter documents before the search, not after?**
One forgotten filter afterwards leaks text. Hidden documents would also affect the ranking.

**How is model-written SQL made safe?**
SQLite calls `authorize` for every table, column and function in the query. Anything not listed is refused, so `DROP`, `UPDATE` and hidden columns all fail, even inside a subquery or `ORDER BY`. Rows are capped at 20 and queries stop after 2 seconds.

**Why leave Aadhaar out of HR's columns when masking exists?**
Masking matches a format. `SUBSTR(aadhaar, 1, 6)` would slip past it. A column you cannot read has no such gap.

**What if the injection check misses an attack?**
It can: it is a list of patterns. That is why it is not the main defence. `test_a_fooled_model_still_cannot_leak` assumes the model has been fooled and shows the database and output check still hold.

**Why does the algorithm have to be fixed in `jwt.decode`?**
Otherwise an attacker could send a token that says `"alg": "none"` and pick any role.

**What does fail closed mean here?**
If any step crashes, the answer is a refusal. If the audit record cannot be written, there is no answer either.

## What a production version would change

| Prototype | Production |
|---|---|
| `login` with no password | Keycloak or another OAuth 2.0 / OIDC provider |
| SQLite with an authorizer | SQL Server with one read-only login per role |
| Keyword search (BM25) | BM25 plus vector search |
| Regex PII and injection checks | Presidio and NeMo Guardrails |

Known gaps: names are not treated as PII, unusual injection wording can get through, and there is no rate limiting.

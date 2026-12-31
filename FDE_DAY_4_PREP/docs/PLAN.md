# OmniGuard build plan

OmniGuard is an internal assistant for a fictional firm, Zentara Components. It answers
questions from 20 documents and a SQL Server database, and what it can see depends on
the role in the caller's token.

## Stages

Each stage is verified and committed before the next one starts.

| # | Stage | Verified by |
|---|---|---|
| 1 | Plan and folder structure | this file |
| 2 | Compose stack and health checks | every service reports healthy |
| 3 | Data generation and loading | row and chunk counts, repeatable with the same seed |
| 4 | Login and roles | real PKCE login for all four users |
| 5 | Document RAG | role filter tests against live Qdrant and BM25 |
| 6 | Text-to-SQL | guard unit tests, plus database grants tested without the guard |
| 7 | PII masking and guardrails | leak tests, injection tests, fail-closed tests |
| 8 | UI, audit log, evaluation, docs | full test run and evaluation report |

## Folder structure

```
FDE_DAY_4_PREP/
  compose.yaml            services, health checks, memory limits
  Dockerfile              one image for the API, the loader and the tests
  .env.example            every setting, no real values
  requirements.in/.txt    direct pins / full lock
  scripts/init_env.py     writes .env with random passwords
  keycloak/realm.json     realm, client, roles, demo users
  omniguard/              the application (one module per control)
  omniguard/rails/        NeMo Guardrails config
  datagen/                seeded data generator and loader
  ui/                     Streamlit chat UI
  tests/unit/             no services needed
  tests/integration/      run against the live stack
  eval/                   20 questions and the scoring script
  docs/                   architecture, decisions, security, demo, viva
```

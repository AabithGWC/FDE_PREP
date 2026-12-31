# llm_observability

LangSmith observability examples based on [campusx-official/langsmith-masterclass](https://github.com/campusx-official/langsmith-masterclass), adapted to use Domo's AI Service Layer via `domo_client.py`.

## Included Scripts
- `1_simple_llm_call.py` — Simple prompt → model → parser chain
- `2_sequential_chain.py` — Two-step sequential chain
- `3_rag_v1.py` – `3_rag_v4.py` — RAG pipelines over `islr.pdf` with progressive LangSmith tracing and disk-cached FAISS index (`v4`)
- `4_agent.py` — ReAct agent with search and weather tools
- `5_langgraph.py` — Parallel LangGraph essay evaluator with structured output
- `domo_client.py` — Custom LangChain `BaseChatModel` and `Embeddings` wrapper for Domo AI APIs

## Setup
1. Create and activate a virtual environment, then install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Add your LangSmith and Domo credentials in `.env` (not committed):
   ```env
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
   LANGCHAIN_API_KEY=<your-langsmith-key>
   LANGCHAIN_PROJECT=langsmith-demo

   DOMO_API_KEY=<your-domo-token>
   DOMO_BASE_URL=https://<your-instance>.domo.com/api
   DOMO_MODEL=domo.openai.gpt-5.5
   ```
3. Run any script from this folder, e.g.:
   ```powershell
   python 1_simple_llm_call.py
   ```

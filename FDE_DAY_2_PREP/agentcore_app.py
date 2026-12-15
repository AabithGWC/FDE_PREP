"""
OPTIONAL: run the same agent as a managed agent on Amazon Bedrock AgentCore Runtime.

AgentCore Runtime hosts the agent for you (scaling, an isolated session per user, logs).
Our code doesn't change: AgentCore calls `invoke` with the request body, and we return JSON.
Step limits, loop detection and retries still live in OUR code. Hosting doesn't replace them.

Not tested here (needs AWS). Check the commands against the current AWS AgentCore docs:
    pip install bedrock-agentcore bedrock-agentcore-starter-toolkit
    python agentcore_app.py          # local server on port 8080, then:
    curl -X POST http://localhost:8080/invocations -H "Content-Type: application/json" \
         -d '{"prompt": "Where is ORD-1002?"}'
    agentcore configure -e agentcore_app.py
    agentcore launch                 # deploy to AWS
    agentcore invoke '{"prompt": "Where is ORD-1002?"}'

Store OLLAMA_API_KEY as a secret in AWS (e.g. Secrets Manager), not in the image.
"""

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from resilient_agent import ResilientAgent

app = BedrockAgentCoreApp()
agent = ResilientAgent()  # safe to share: every run() builds its own RunState


@app.entrypoint
def invoke(payload: dict) -> dict:
    prompt = (payload or {}).get("prompt", "").strip()
    if not prompt:
        return {"status": "bad_request", "answer": "Send a JSON body like {\"prompt\": \"...\"}."}
    result = agent.run(prompt)
    # Return the status and counts so callers (and dashboards) can see stops, not just answers.
    return {"status": result.status, "answer": result.answer,
            "steps": result.steps, "tool_calls": result.tool_calls, "trace": result.trace}


if __name__ == "__main__":
    app.run()

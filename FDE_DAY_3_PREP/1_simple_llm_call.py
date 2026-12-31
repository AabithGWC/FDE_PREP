from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from domo_client import get_chat_model

load_dotenv()

# Simple one-line prompt
prompt = PromptTemplate.from_template("{question}")

model = get_chat_model()
parser = StrOutputParser()

# Chain: prompt → model → parser
chain = prompt | model | parser

# Run it
result = chain.invoke({"question": "who is ms dhoni ?"})
print(result)

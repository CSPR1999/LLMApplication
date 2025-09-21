from langchain_openai import ChatOpenAI
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv
import os

load_dotenv()
open_api_key = os.getenv("OPENAI_API_KEY")

####
# max_tokens = Limits the total number of tokens - eords and puntuation in the output. Limits the length of output
# temperature = controls the randomness of model output. 0 -> more randome(creative) 1 -> deterministic and focused
####
llm = ChatOpenAI(model="gpt-4o-mini", max_tokens=1000, temperature=0, api_key=open_api_key)


# In memory store for chat histories
# Chat Histories can be parameterized using session_id or (user_id, session_id), etc...
store = {}
def get_chat_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store.get(session_id)


####
# Creating a Prompt Template 
# ChatPromptTemplate.from_messages() - builds a chat style prompts, which is a list of role-tagged messages (system, human, ai, etc.).
# A tuple (role, template), or
# A special placeholder like MessagesPlaceholder(variable_name="history").
# But sometimes you don’t just want to insert one string — you want to insert an entire conversation history (e.g. alternating human/AI turns).
# That’s what MessagesPlaceholder(variable_name="history") does.
####
prompt = ChatPromptTemplate.from_messages([
    ("system", "You as a useful AI assistant"),
    MessagesPlaceholder(variable_name="history"),
    ("human","{input}")
])



# Combining prompt and LLM
chain = prompt | llm


# Wrapping the chain with message history
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_chat_history,
    input_messages_key="input",
    history_messages_key="history"
)

#Invoking the chain
session_id = "user_1"

response1 = chain_with_history.invoke(
    {"input": "Hello, How are you?"},
    config={"configurable": {"session_id": session_id}}
)
print("AI Response: ", response1.content)

response2 = chain_with_history.invoke(
    {"input": "What was my previous message"},
    config={"configurable": {"session_id": session_id}}
)
print("AI Response: ", response2.content)


# Printing Conversaiton History
print("\n")
print(get_chat_history(session_id))

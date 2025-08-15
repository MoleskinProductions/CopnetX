from __future__ import annotations
from typing import Any, Dict
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.ollama import ChatOllama

def build_llm(model: str) -> ChatOllama:
    return ChatOllama(model=model, temperature=0.2)

def simple_chain(model: str, system: str):
    llm = build_llm(model)
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "{input}")
    ])
    return prompt | llm

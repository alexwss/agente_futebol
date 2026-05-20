from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


def guardrail_topico(pergunta: str, llm: ChatOpenAI) -> bool:
    """Retorna True se a pergunta for sobre regras do futebol."""
    msgs = [
        SystemMessage(
            content=(
                "Você é um classificador de perguntas. "
                "Responda APENAS com 'sim' ou 'não', sem mais texto."
            )
        ),
        HumanMessage(
            content=(
                f"A pergunta a seguir é sobre regras do futebol (futebol de campo)?\n\n"
                f"Pergunta: {pergunta}"
            )
        ),
    ]
    resultado = llm.invoke(msgs)
    return "sim" in resultado.content.strip().lower()

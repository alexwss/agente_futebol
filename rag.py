from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import BASE_URL, API_KEY, LLM_MODEL

_PROMPT = PromptTemplate.from_template(
    "Use o contexto abaixo para responder à pergunta.\n\n"
    "Contexto:\n{context}\n\n"
    "Pergunta: {question}\n\n"
    "Resposta:"
)


def criar_llm() -> ChatOpenAI:
    return ChatOpenAI(
        openai_api_base=BASE_URL,
        openai_api_key=API_KEY,
        model=LLM_MODEL,
    )


def criar_qa_chain(llm: ChatOpenAI, retriever):
    """Retorna uma função chain(pergunta) -> {"result": str, "source_documents": list}."""
    _chain = _PROMPT | llm | StrOutputParser()

    def _format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def chain(pergunta: str) -> dict:
        docs = retriever.invoke(pergunta)
        result = _chain.invoke({"context": _format_docs(docs), "question": pergunta})
        return {"result": result, "source_documents": docs}

    return chain

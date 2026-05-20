from indexer import obter_vectorstore
from rag import criar_llm, criar_qa_chain
from guardrails import guardrail_topico
from display import exibir_resposta


def main():
    vectorstore = obter_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )
    llm = criar_llm()
    qa_chain = criar_qa_chain(llm, retriever)

    print("Agente de Regras do Futebol pronto. Digite 'sair' para encerrar.\n")
    while True:
        pergunta = input("Pergunta: ").strip()
        if not pergunta:
            continue
        if pergunta.lower() in ("sair", "exit", "quit"):
            print("Encerrando.")
            break
        if not guardrail_topico(pergunta, llm):
            print("Só respondo perguntas sobre regras do futebol. Tente novamente.\n")
            continue
        resposta = qa_chain(pergunta)
        exibir_resposta(resposta)


if __name__ == "__main__":
    main()

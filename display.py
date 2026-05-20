def exibir_resposta(resposta: dict) -> None:
    print(f"\nResposta:\n{resposta['result']}")
    print("\n--- Fontes utilizadas ---")
    for i, doc in enumerate(resposta["source_documents"], start=1):
        fonte = doc.metadata.get("source", "Desconhecida")
        pagina = doc.metadata.get("page", "N/A")
        print(f"\n[{i}] {fonte} | Página {pagina}")
        print(doc.page_content.strip())
    print()

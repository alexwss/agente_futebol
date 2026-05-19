import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

load_dotenv()

BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.5-9b")
PDF_PATH = os.getenv("PDF_PATH", "pdf/Regras_do_Jogo_2023_24.pdf")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_regra_futebol")

embeddings = OpenAIEmbeddings(
    openai_api_base=BASE_URL,
    openai_api_key=API_KEY,
    model=EMBEDDING_MODEL,
    check_embedding_ctx_length=False,
)


def obter_vectorstore() -> Chroma:
    """Carrega o índice existente se tiver documentos; caso contrário indexa o PDF."""
    sqlite = os.path.join(CHROMA_DIR, "chroma.sqlite3")
    if os.path.isfile(sqlite):
        vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
        count = vs._collection.count()
        if count > 0:
            print(f"Índice existente carregado ({count} chunks).\n")
            return vs
        print("Arquivo de índice encontrado, mas vazio. Re-indexando...")

    return _indexar_pdf()


def _indexar_pdf() -> Chroma:
    print(f"Indexando PDF: {PDF_PATH}")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"  {len(documents)} páginas carregadas.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    print(f"  {len(chunks)} chunks criados.")

    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print("  Índice salvo no ChromaDB.\n")
    return vs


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


def exibir_resposta(resposta: dict):
    print(f"\nResposta:\n{resposta['result']}")
    print("\n--- Fontes utilizadas ---")
    for i, doc in enumerate(resposta["source_documents"], start=1):
        fonte = doc.metadata.get("source", "Desconhecida")
        pagina = doc.metadata.get("page", "N/A")
        print(f"\n[{i}] {fonte} | Página {pagina}")
        print(doc.page_content.strip())
    print()


def main():
    vectorstore = obter_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )

    llm = ChatOpenAI(
        openai_api_base=BASE_URL,
        openai_api_key=API_KEY,
        model=LLM_MODEL,
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )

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

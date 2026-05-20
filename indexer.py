import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

from config import BASE_URL, API_KEY, EMBEDDING_MODEL, PDF_PATH, CHROMA_DIR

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

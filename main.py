# carregar pdf e dividir em chunks
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# criar embeddings e armazenar no chromadb
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

#Cadeia RAG
from langchain_classic.chains import RetrievalQA

CAMINHO_PDF = "pdf/Regras_do_Jogo_2023_24.pdf"

# Carrega o PDF
loader = PyPDFLoader(CAMINHO_PDF)
documents = loader.load()

# Quantidade de paginas carregadas
print(f"Quantidade de páginas carregadas: {len(documents)}")
len(documents)

# Criar chunks de texto
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# Quantidade de chunks criados
print(f"Quantidade de chunks criados: {len(chunks)}")
len(chunks)

# inicializar o embedding usando LM Studio
# Instância básica apontando para o servidor local do LM Studio
embeddings = OpenAIEmbeddings(
    openai_api_base="http://localhost:1234/v1",
    openai_api_key="lm-studio",
    model="text-embedding-nomic-embed-text-v1.5",
    check_embedding_ctx_length=False
)

# Criar o vetor store usando ChromaDB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_regra_futebol"
)

# Criar retriever a partir do vetor store
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

llm = ChatOpenAI(
    openai_api_base="http://localhost:1234/v1",
    model="qwen/qwen3.5-9b",
    #openai_api_key=os.getenv("OPENAI_API_KEY")
    openai_api_key="lm-studio"
)

# Criar a cadeia de RAG
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# Pergunta de exemplo
pergunta = "Quais são as regras para um pênalti no futebol?"
print(f"Pergunta: {pergunta}")

resposta = qa_chain(pergunta)
print(f"Resposta: {resposta['result']}")

print("\nTextos utilizados como fonte para resposta:")

for i, doc in enumerate(resposta['source_documents'], start=1):
    print(f"--- Trecho {i} ---")
    print(f"Fonte: {doc.metadata.get('source', 'Desconhecida')}")
    print(f"Página: {doc.metadata.get('page', 'N/A')}")
    print(f"Conteúdo:")
    print(doc.page_content)
    print("\n")


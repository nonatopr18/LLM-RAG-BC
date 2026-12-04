

from pathlib import Path
import re

import streamlit as st

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ==========================================================
# CONFIGURAÇÕES
# ==========================================================

DIRETORIO_PROJETO = Path(__file__).resolve().parent

# Banco produzido pelo arquivo criar_db_doclin.py.
PASTAS_BANCO = ("db_doclin", "db_docling")

NOME_COLECAO = "documentos_pdf"

MODELO_EMBEDDING = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

QUANTIDADE_PADRAO_DOCUMENTOS = 14

# Tamanho máximo solicitado para cada resposta.
LIMITE_PALAVRAS_RESPOSTA = 80


# ==========================================================
# CONFIGURAÇÃO DO STREAMLIT
# ==========================================================

st.set_page_config(
    page_title="Agente Virtual Financeiro",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# ESTILO
# ==========================================================

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1100px;
            padding-top: 2rem;
            padding-bottom: 5rem;
        }

        .titulo-principal {
            font-size: 38px;
            font-weight: 700;
            color: #1565C0;
            margin-bottom: 5px;
        }

        .subtitulo {
            color: #666666;
            font-size: 17px;
            margin-bottom: 25px;
        }

        .status-ok {
            background-color: #DFF2E1;
            color: #185C25;
            border: 1px solid #A8D5AE;
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 20px;
        }

        .status-aviso {
            background-color: #FFF3CD;
            color: #664D03;
            border: 1px solid #FFECB5;
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 20px;
        }

        .fonte-documento {
            background-color: #F5F7FA;
            border-left: 4px solid #1565C0;
            padding: 12px;
            border-radius: 6px;
            margin-bottom: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# CARREGAR O BANCO CHROMA
# ==========================================================

@st.cache_resource(
    show_spinner="Carregando o banco de documentos..."
)
def carregar_banco_vetorial():
    """
    Carrega o modelo de embeddings e abre o banco Chroma.
    """

    caminho = next(
        (
            DIRETORIO_PROJETO / pasta
            for pasta in PASTAS_BANCO
            if (DIRETORIO_PROJETO / pasta / "chroma.sqlite3").is_file()
        ),
        None,
    )
    if caminho is None:
        raise FileNotFoundError(
            "Coloque a pasta db_doclin ou db_docling com chroma.sqlite3 "
            "ao lado de app_doclin.py."
        )

    funcao_embedding = HuggingFaceEmbeddings(
        model_name=MODELO_EMBEDDING,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    banco = Chroma(
        persist_directory=str(caminho),
        embedding_function=funcao_embedding,
        collection_name=NOME_COLECAO
    )

    quantidade_registros = banco._collection.count()

    if quantidade_registros == 0:
        raise ValueError(
            f"A coleção '{NOME_COLECAO}' está vazia. "
            "Crie novamente o banco com os documentos PDF."
        )

    return banco, quantidade_registros, caminho.name


# ==========================================================
# FUNÇÕES AUXILIARES
# ==========================================================

def obter_nome_fonte(documento):
    """
    Obtém somente o nome do arquivo de origem.
    """

    fonte = documento.metadata.get(
        "source",
        "Fonte não identificada"
    )

    try:
        return Path(str(fonte)).name
    except Exception:
        return str(fonte)


def obter_pagina(documento):
    """
    Obtém o número da página do documento.
    """

    pagina = documento.metadata.get("page")

    if pagina is None:
        return None

    try:
        # O criar_db_docling.py salva a página começando em zero.
        return int(pagina) + 1
    except (TypeError, ValueError):
        return pagina


def pesquisar_documentos(
    pergunta,
    banco,
    quantidade_documentos
):
    """
    Pesquisa no Chroma os documentos mais semelhantes.
    """

    pergunta_expandida = ampliar_pergunta_para_busca(pergunta)

    documentos = banco.similarity_search(
        query=pergunta_expandida,
        k=quantidade_documentos
    )

    return documentos


def ampliar_pergunta_para_busca(pergunta):
    """
    Acrescenta termos equivalentes para melhorar perguntas muito curtas.
    A ampliação acrescenta sinônimos somente à consulta vetorial.
    """

    texto = pergunta.lower()
    complementos = []

    if any(
        termo in texto
        for termo in ["juro", "juros", "selic", "taxa"]
    ):
        complementos.append(
            "taxa Selic taxa básica de juros percentual ao ano "
            "decisão do Copom manutenção elevação redução"
        )

    if any(
        termo in texto
        for termo in ["reunião", "reuniao", "copom", "próxima", "proxima"]
    ):
        complementos.append(
            "data calendário próxima reunião do Copom "
            "Comitê de Política Monetária"
        )

    if not complementos:
        return pergunta

    return pergunta + " " + " ".join(complementos)


def gerar_resposta_extrativa(pergunta, documentos):
    """
    Seleciona diretamente a frase mais relacionada do PDF.
    """

    stopwords = {
        "a", "o", "as", "os", "de", "da", "do", "das", "dos",
        "e", "em", "para", "por", "qual", "quais", "foi", "será",
        "sera", "nos", "nas", "um", "uma", "que", "pelo", "pela"
    }

    termos = {
        termo
        for termo in re.findall(r"[a-záàâãéêíóôõúç]+", pergunta.lower())
        if len(termo) > 2 and termo not in stopwords
    }

    candidatos = []

    for documento in documentos:
        texto = re.sub(r"\s+", " ", documento.page_content).strip()
        frases = re.split(r"(?<=[.!?])\s+", texto)

        for frase in frases:
            frase = frase.strip()

            if len(frase) < 30:
                continue

            frase_minuscula = frase.lower()
            pontuacao = sum(
                1 for termo in termos if termo in frase_minuscula
            )

            if any(t in pergunta.lower() for t in ["selic", "juro", "taxa"]):
                if "selic" in frase_minuscula:
                    pontuacao += 5
                if "%" in frase:
                    pontuacao += 4
                if "a.a" in frase_minuscula or "ao ano" in frase_minuscula:
                    pontuacao += 2

            if any(t in pergunta.lower() for t in ["data", "quando", "reunião", "reuniao"]):
                if "reuni" in frase_minuscula:
                    pontuacao += 3
                if re.search(r"\b\d{1,2}\s+e\s+\d{1,2}\s+de\s+[a-zç]+", frase_minuscula):
                    pontuacao += 5

            candidatos.append((pontuacao, frase, documento))

    if not candidatos:
        return None, None

    pontuacao, melhor_frase, fonte = max(candidatos, key=lambda item: item[0])
    if pontuacao == 0:
        return None, None
    palavras = melhor_frase.split()

    if len(palavras) > LIMITE_PALAVRAS_RESPOSTA:
        melhor_frase = " ".join(
            palavras[:LIMITE_PALAVRAS_RESPOSTA]
        ).rstrip(",;:") + "..."

    return melhor_frase, fonte


def gerar_resposta(pergunta, banco, quantidade_documentos):
    documentos = pesquisar_documentos(
        pergunta=pergunta,
        banco=banco,
        quantidade_documentos=quantidade_documentos,
    )
    trecho, fonte = gerar_resposta_extrativa(pergunta, documentos)

    if trecho is None:
        trecho = "Não encontrei uma frase diretamente relacionada à pergunta."

    return trecho, fonte, documentos


def mostrar_resposta(conteudo, fonte, documentos):
    st.write(conteudo)

    if fonte is not None:
        pagina = obter_pagina(fonte)
        referencia = obter_nome_fonte(fonte)
        if pagina is not None:
            referencia += f" · página {pagina}"
        st.caption(referencia)

    if documentos:
        with st.expander("Ver trechos recuperados"):
            for documento in documentos:
                st.write(obter_nome_fonte(documento))
                pagina = obter_pagina(documento)
                if pagina is not None:
                    st.caption(f"Página {pagina}")
                st.markdown(documento.page_content)


# ==========================================================
# CABEÇALHO
# ==========================================================

st.markdown(
    '<div class="titulo-principal">'
    'Assistente Virtual IID - Análise Conjuntural do Brasil'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitulo">
        Faça perguntas sobre os documentos armazenados
        no banco vetorial.
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# BARRA LATERAL
# ==========================================================

with st.sidebar:
    st.header("⚙️ Configurações")

    quantidade_documentos = st.slider(
        label="Quantidade de trechos consultados",
        min_value=1,
        max_value=14,
        value=QUANTIDADE_PADRAO_DOCUMENTOS,
        step=1,
        help="Os trechos consultados aparecem junto à resposta."
    )

    st.divider()

    st.subheader("Consulta documental")
    st.write("**Resposta:** trecho extraído do documento")
    st.write("**Embeddings:** Hugging Face em CPU")

    st.divider()

    if st.button(
        "🗑️ Limpar conversa",
        use_container_width=True
    ):
        st.session_state.mensagens = []
        st.rerun()


# ==========================================================
# INICIALIZAR O SISTEMA
# ==========================================================

try:
    banco, total_registros, pasta_banco = carregar_banco_vetorial()

    st.markdown(
        f"""
        <div class="status-ok">
            ✅ Sistema carregado.
            O banco possui <strong>{total_registros}</strong>
            trechos na pasta <strong>{pasta_banco}</strong>.
        </div>
        """,
        unsafe_allow_html=True
    )

except Exception as erro:
    st.error(f"Erro ao iniciar o sistema: {erro}")

    st.markdown(
        """
        Verifique:

        1. Se a pasta `db_doclin` ou `db_docling` está junto deste arquivo;
        2. Se a coleção se chama `documentos_pdf`;
        3. Se existe `chroma.sqlite3` dentro da pasta do banco;
        4. Se as bibliotecas foram instaladas.
        """
    )

    st.stop()


# ==========================================================
# HISTÓRICO DA CONVERSA
# ==========================================================

if "mensagens" not in st.session_state:
    st.session_state.mensagens = []


for mensagem in st.session_state.mensagens:
    papel = mensagem["papel"]
    conteudo = mensagem["conteudo"]

    with st.chat_message(papel):
        mostrar_resposta(
            conteudo, mensagem.get("fonte"), mensagem.get("documentos", [])
        )


# ==========================================================
# CAMPO DA PERGUNTA
# ==========================================================

pergunta = st.chat_input(
    "Digite uma pergunta sobre os documentos..."
)


# ==========================================================
# PROCESSAR A PERGUNTA
# ==========================================================

if pergunta:
    pergunta = pergunta.strip()

    if pergunta:
        # Salvar pergunta no histórico
        st.session_state.mensagens.append(
            {
                "papel": "user",
                "conteudo": pergunta
            }
        )

        # Mostrar pergunta
        with st.chat_message("user"):
            st.markdown(pergunta)

        # Criar resposta
        with st.chat_message("assistant"):
            with st.spinner(
                "Pesquisando nos documentos..."
            ):
                try:
                    resposta, fonte, documentos = gerar_resposta(
                        pergunta=pergunta,
                        banco=banco,
                        quantidade_documentos=quantidade_documentos
                    )

                    mostrar_resposta(resposta, fonte, documentos)

                    # Salvar resposta no histórico
                    st.session_state.mensagens.append(
                        {
                            "papel": "assistant",
                            "conteudo": resposta,
                            "fonte": fonte,
                            "documentos": documentos
                        }
                    )

                except Exception as erro:
                    mensagem = f"Não foi possível consultar o banco: {erro}"

                    st.error(mensagem)

                    st.session_state.mensagens.append(
                        {
                            "papel": "assistant",
                            "conteudo": mensagem,
                            "documentos": []
                        }
                    )

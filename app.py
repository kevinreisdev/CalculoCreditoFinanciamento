"""App Streamlit: simulador de crédito para a primeira moto.

Rodar:  streamlit run app.py

PROJETO EDUCACIONAL. Não é análise de crédito real.
"""

import streamlit as st

from src.bureau import consultar_score, faixa_do_score
from src.config import (
    CAMINHO_MODELO,
    IDADE_MINIMA,
    LIMITE_COMPROMETIMENTO,
    PRAZO_MAXIMO,
    PRAZO_MINIMO,
)
from src.cpf import mascarar_cpf, validar_cpf
from src.explicacao import listar_fatores, resumir_decisao
from src.formatacao import formatar_percentual, formatar_reais
from src.predicao import ModeloCredito, Solicitacao, calcular_features
from src.regras import parcela_necessaria
from src.sugestoes import maior_parcela_aprovada, menor_prazo_viavel

st.set_page_config(page_title="Minha primeira moto", page_icon="🏍️", layout="centered")


# ---------------------------------------------------------------------------
# Carregamento do modelo
# ---------------------------------------------------------------------------
# @st.cache_resource: o Streamlit roda este arquivo de novo a CADA clique.
# Sem cache, recarregaríamos o modelo toda vez (lento). Com cache, ele é
# carregado uma única vez e reaproveitado.
@st.cache_resource(show_spinner="Carregando o modelo...")
def carregar_modelo() -> ModeloCredito:
    return ModeloCredito()


def indicador_comprometimento(comprometimento: float) -> None:
    """Barra colorida mostrando onde a parcela cai em relação à renda.

    Escala de 0% a 60%: verde até 30%, amarelo até 40%, vermelho acima.
    """
    escala_maxima = 0.60
    posicao = min(comprometimento, escala_maxima) / escala_maxima * 100
    st.markdown(
        f"""
        <div style="position:relative;height:16px;border-radius:8px;margin:28px 0 6px 0;
             background:linear-gradient(to right,#2e7d32 0%,#2e7d32 50%,#f9a825 50%,
             #f9a825 66.6%,#c62828 66.6%,#c62828 100%);">
          <div style="position:absolute;left:calc({posicao:.1f}% - 3px);top:-22px;
               font-size:13px;font-weight:600;transform:translateX(-40%);">
               {formatar_percentual(comprometimento)}</div>
          <div style="position:absolute;left:calc({posicao:.1f}% - 3px);top:-5px;width:6px;
               height:26px;border-radius:3px;background:#222;border:2px solid #fff;"></div>
        </div>
        <div style="position:relative;height:16px;font-size:12px;opacity:.75;">
          <span style="position:absolute;left:0;">0%</span>
          <span style="position:absolute;left:50%;transform:translateX(-50%);">30%</span>
          <span style="position:absolute;left:66.6%;transform:translateX(-50%);">40%</span>
          <span style="position:absolute;right:0;">60%+</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------
st.title("🏍️ Minha primeira moto")
st.caption("Simulador educacional de crédito com Machine Learning")
st.warning(
    "**Projeto educacional.** Banco, score e regras são fictícios. "
    "Isto não é uma análise de crédito real.",
    icon="🎓",
)

if not CAMINHO_MODELO.exists():
    st.error("Modelo não encontrado. Rode `python -m src.train` na raiz do projeto.")
    st.stop()

modelo = carregar_modelo()

# ---------------------------------------------------------------------------
# Formulário
# ---------------------------------------------------------------------------
# st.form agrupa os campos: o app só processa quando o botão é clicado,
# e não a cada número digitado.
with st.form("pedido"):
    cpf = st.text_input("CPF", key="cpf", placeholder="000.000.000-00", help="Use um CPF de teste (ex.: 4devs).")
    col1, col2 = st.columns(2)
    idade = col1.number_input("Idade", key="idade", min_value=14, max_value=100, value=22, step=1)
    renda = col2.number_input("Renda mensal (R$)", key="renda", min_value=100.0, value=2500.0, step=100.0)
    valor_moto = col1.number_input("Valor da moto (R$)", key="valor_moto", min_value=1000.0, value=15000.0, step=500.0)
    prazo = col2.number_input(
        "Prazo (meses)", key="prazo", min_value=PRAZO_MINIMO, max_value=PRAZO_MAXIMO, value=36, step=1
    )
    parcela = st.number_input("Valor da parcela desejada (R$)", key="parcela", min_value=10.0, value=700.0, step=10.0)
    enviado = st.form_submit_button("Simular crédito", type="primary", width="stretch")

st.caption(
    "🔒 **LGPD:** o CPF é usado só para consultar o score simulado e **não é salvo** "
    "(nem em arquivo, nem em banco, nem em log). Na tela ele aparece mascarado. "
    "Usamos apenas os dados necessários para a simulação (princípio da minimização)."
)

if not enviado:
    st.stop()

# ---------------------------------------------------------------------------
# Bureau simulado
# ---------------------------------------------------------------------------
if not validar_cpf(cpf):
    st.error("CPF inválido. Confira os dígitos (os dois últimos são verificadores).")
    st.stop()

score = consultar_score(cpf)
# A partir daqui o CPF não é mais usado: a Solicitacao nem tem campo para ele.
solicitacao = Solicitacao(
    idade=int(idade),
    renda=float(renda),
    valor_moto=float(valor_moto),
    prazo=int(prazo),
    parcela=float(parcela),
    score=score,
)

st.subheader("Consulta ao bureau (simulado)")
c1, c2 = st.columns(2)
# O Streamlit interpreta "*" como negrito/itálico (Markdown); a barra invertida
# faz os asteriscos aparecerem como texto.
c1.metric("CPF", mascarar_cpf(cpf).replace("*", "\\*"))
c2.metric("Score", f"{score} / 1000", faixa_do_score(score), delta_color="off", delta_arrow="off")

# ---------------------------------------------------------------------------
# Decisão do modelo
# ---------------------------------------------------------------------------
probabilidade = modelo.probabilidade(solicitacao)
aprovado = modelo.aprova(solicitacao)
fatores = listar_fatores(solicitacao)

st.subheader("Resultado")
if aprovado:
    st.success(f"### ✅ Aprovado\nProbabilidade de aprovação: **{probabilidade:.0%}**")
else:
    st.error(f"### ❌ Negado\nProbabilidade de aprovação: **{probabilidade:.0%}**")

st.markdown(f"**Por quê?** {resumir_decisao(aprovado, fatores)}")
with st.expander("Ver todos os fatores"):
    for fator in fatores:
        st.markdown(f"{fator.icone} {fator.descricao[0].upper()}{fator.descricao[1:]}")

# ---------------------------------------------------------------------------
# Indicador de comprometimento de renda
# ---------------------------------------------------------------------------
st.subheader("Comprometimento de renda")
comprometimento = calcular_features(solicitacao)["comprometimento"]
indicador_comprometimento(comprometimento)
st.caption(
    f"A parcela de {formatar_reais(solicitacao.parcela)} representa "
    f"{formatar_percentual(comprometimento)} da sua renda. Bancos costumam aceitar "
    f"até ~{formatar_percentual(LIMITE_COMPROMETIMENTO)}, para sobrar dinheiro para o resto da vida."
)

# ---------------------------------------------------------------------------
# Sugestões (só quando negado)
# ---------------------------------------------------------------------------
if not aprovado:
    st.subheader("💡 Alternativas")
    if solicitacao.idade < IDADE_MINIMA:
        st.info("Menores de 18 anos não podem contratar financiamento sozinhos.")
    else:

        with st.spinner("Procurando alternativas..."):
            parcela_max = maior_parcela_aprovada(solicitacao, modelo.aprova)
            prazo_viavel = menor_prazo_viavel(solicitacao, modelo.aprova)

        minima = float(parcela_necessaria(solicitacao.valor_moto, solicitacao.prazo))
        if parcela_max is not None:
            st.markdown(
                f"- **Maior parcela aprovada em {solicitacao.prazo} meses:** "
                f"{formatar_reais(parcela_max)} (a mínima para quitar a moto nesse prazo é "
                f"{formatar_reais(minima)})."
            )
        else:
            st.markdown(
                f"- Em {solicitacao.prazo} meses, nenhuma parcela que quite a moto seria aprovada "
                f"(a mínima seria {formatar_reais(minima)})."
            )

        if prazo_viavel is not None:
            novo_prazo, nova_parcela = prazo_viavel
            st.markdown(
                f"- **Aumentar o prazo para {novo_prazo} meses:** parcela de "
                f"{formatar_reais(nova_parcela)}, que tende a ser aprovada. "
                f"Atenção: prazo maior = mais juros no total "
                f"({formatar_reais(nova_parcela * novo_prazo)} pagos ao final)."
            )
        else:
            st.markdown(f"- Nem com {PRAZO_MAXIMO} meses a parcela fica viável para esta moto.")

        if parcela_max is None and prazo_viavel is None:
            st.info(
                "Outras saídas: dar uma entrada maior, escolher uma moto mais barata "
                "ou melhorar o score pagando contas em dia."
            )

with st.expander("🤓 Como este simulador funciona?"):
    st.markdown(
        """
1. **Bureau simulado:** o CPF passa por um *hash* (SHA-256) que gera sempre o mesmo score.
2. **Features:** calculamos idade, score, comprometimento de renda, cobertura da parcela e prazo.
3. **Rede neural:** um modelo treinado com 20 mil pedidos *sintéticos* devolve a probabilidade de aprovação.
4. **Decisão:** probabilidade ≥ 50% → Aprovado.
5. **Alternativas:** perguntamos ao próprio modelo "e se a parcela/prazo fosse outro?".
        """
    )

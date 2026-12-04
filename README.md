# 🏍️ Minha primeira moto: simulador de crédito com Machine Learning

> ⚠️ **AVISO: PROJETO EDUCACIONAL.** O banco, o score de crédito, a taxa de juros
> e as regras são **fictícios**. Este projeto **não é análise de crédito real** e não
> deve ser usado para decidir nada sobre pessoas de verdade.

Um jovem quer financiar a primeira moto. O app pede alguns dados, consulta um
**bureau de crédito simulado**, pergunta a uma **rede neural** se o banco aprovaria
e, se a resposta for "não", sugere alternativas.

**Stack:** Python 3.13 (também roda no 3.11) · TensorFlow/Keras · Streamlit · NumPy · Pandas · pytest

---

## Estrutura

```
credito-moto/
├── app.py                    # interface Streamlit
├── requirements.txt          # dependências com versões fixadas
├── pytest.ini                # configuração dos testes
├── .gitignore
├── README.md
├── modelo/                   # modelo treinado (VERSIONADO no Git)
│   ├── modelo_credito.keras
│   └── normalizacao.json
├── dados/                    # dataset gerado no treino (ignorado pelo Git)
├── src/
│   ├── config.py             # constantes: limites, taxa, caminhos, features
│   ├── cpf.py                # validação e máscara do CPF
│   ├── bureau.py             # score simulado (hash do CPF)
│   ├── regras.py             # contas financeiras + política de crédito
│   ├── dados.py              # geração do dataset sintético
│   ├── normalizacao.py       # padronização das features
│   ├── train.py              # script de treino (python -m src.train)
│   ├── predicao.py           # carrega o modelo e prevê
│   ├── sugestoes.py          # busca binária da parcela + prazo viável
│   ├── explicacao.py         # explica a decisão em português simples
│   └── formatacao.py         # R$ 1.234,56 e 42%
└── tests/
    ├── test_cpf.py
    ├── test_bureau.py
    ├── test_regras.py        # regras, dataset, sugestões, explicação
    └── test_modelo.py        # bom senso do modelo treinado
```

---

## Como rodar localmente

Precisa do Python 3.11, 3.12 ou 3.13 instalado. Não usamos ambiente virtual neste curso.

```bash
# 1. Instalar as dependências (pode levar alguns minutos: o TensorFlow é grande)
python -m pip install -r requirements.txt

# 2. (Opcional) Treinar o modelo. O repositório já traz um modelo treinado.
python -m src.train

# 3. Rodar os testes
python -m pytest

# 4. Abrir o app (abre no navegador em http://localhost:8501)
python -m streamlit run app.py
```

> No Windows, se `python` não funcionar, troque por `py`.
> Use `python -m ...` em vez de chamar `pip`/`streamlit` direto: assim você garante
> que está usando o mesmo Python em todos os comandos.

### CPFs para testar

Gere CPFs fictícios no [4devs](https://www.4devs.com.br/gerador_de_cpf) ou use
`529.982.247-25`, `123.456.789-09` e `111.444.777-35`. Cada CPF recebe sempre o mesmo
score, então experimente vários até achar um score alto e um baixo.

---

## Como treinar

```bash
python -m src.train
```

O script mostra cada etapa no terminal: geração do dataset, separação
treino/validação/teste, treino, avaliação e onde os arquivos foram salvos.
Ao final, compare três números:

| Referência | O que significa |
|---|---|
| **Acurácia do modelo** | % de acertos em dados que ele nunca viu |
| **Chutar sempre "Negado"** | como só ~23% são aprovados, chutar "não" já acerta ~77%. O modelo precisa ganhar disso |
| **Política original** | o "teto": nem a regra que criou os dados acerta 100%, por causa do ruído |

Depois de treinar, faça commit da pasta `modelo/`: é ela que o app usa no deploy.

---

## Deploy no Streamlit Community Cloud

1. Suba o projeto para um repositório **público** no GitHub, **incluindo a pasta `modelo/`**:
   ```bash
   git init
   git add .
   git commit -m "Simulador de crédito para moto"
   git branch -M main
   git remote add origin https://github.com/SEU_USUARIO/credito-moto.git
   git push -u origin main
   ```
2. Acesse [share.streamlit.io](https://share.streamlit.io) e entre com sua conta do GitHub.
3. Clique em **Create app** → **Deploy a public app from GitHub**.
4. Escolha o repositório, a branch `main` e o arquivo principal `app.py`.
5. Em **Advanced settings**, selecione **Python 3.13** (ou 3.11).
6. Clique em **Deploy**. A primeira instalação demora alguns minutos por causa do TensorFlow.

O Cloud instala o `requirements.txt` sozinho e **não treina nada**: ele só carrega o
modelo que está no repositório.

---

## Conceitos de ML usados (glossário rápido)

- **Dataset:** tabela de exemplos. Cada linha é um pedido; a coluna `aprovado` é o **rótulo** (a resposta certa).
- **Dados sintéticos:** dados inventados por código, com regras que nós controlamos. Dados reais de crédito são sigilosos.
- **Features:** as informações que o modelo recebe: idade, score, comprometimento de renda, cobertura da parcela e prazo.
- **Treino:** o modelo vê milhares de exemplos e ajusta seus números internos (pesos) para errar menos. Cada passada completa é uma **época**.
- **Treino / validação / teste:** o modelo aprende com o treino; a validação avisa se ele está decorando; o teste dá a nota final honesta.
- **Normalização:** colocar todas as features na mesma escala (média 0, desvio 1). Os parâmetros são calculados só no treino e salvos em `normalizacao.json`.
- **Overfitting:** quando o modelo decora o treino (inclusive o ruído) e vai mal em dados novos. Combatemos com rede pequena, ruído nos dados e *early stopping*.
- **Probabilidade:** a rede devolve um número de 0 a 1 (ex.: 0,83 = 83% de chance de aprovação). Acima de 0,5, dizemos "Aprovado".
- **Busca binária:** para achar a maior parcela aprovada, testamos o meio do intervalo e descartamos metade a cada pergunta.

---

## LGPD e privacidade

- O CPF é usado **só** para gerar o score simulado e **não é salvo** em arquivo, banco ou log.
- Na tela ele aparece **mascarado** (`***.456.789-**`).
- A classe `Solicitacao`, que segue para o modelo, **nem tem campo de CPF**
  (princípio da **minimização de dados**: usar só o necessário para a finalidade).
- O modelo **não usa** sexo, raça, endereço ou outros dados que poderiam gerar
  discriminação. A idade entra só para aplicar a exigência legal de 18 anos.

---

## Desafios para praticar

1. Adicione um campo de **entrada** (valor pago à vista) e desconte do valor financiado.
2. Troque a taxa de juros em `config.py`, retreine e veja o que muda nas sugestões.
3. Aumente a rede (ex.: 128 neurônios) e compare a loss de treino e validação. Aparece overfitting?
4. Remova o ruído do rótulo em `dados.py` e veja a acurácia. Por que ela sobe tanto?
5. Mostre um gráfico com a probabilidade de aprovação para parcelas de R$ 100 a R$ 2.000.

# SpamCheck — Rede neural para classificação de SMS

Trabalho Final de **Redes Neurais**, UNINASSAU. Professora **Vitória Freire**.  
**Gabriel Holanda, Victor Milito e Paulo Junior**. **6º período — noite**.  
**Entrega: 2 de dezembro de 2026** (a data específica de apresentação não foi informada).

O protótipo recebe uma mensagem **em inglês** e prevê **normal** ou **spam**.
Usa TF-IDF e uma rede MLP pequena, sem API paga, GPU ou modelos pré-treinados.

## Executar no Google Colab

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GabrielHolandaCosta/rede-neural-spam-classifier/blob/main/notebooks/SpamCheck.ipynb)

1. Abra `notebooks/SpamCheck.ipynb` no Colab pelo botão acima, depois que o notebook estiver publicado no GitHub. Alternativa: envie esse arquivo em **Arquivo > Fazer upload de notebook**.
2. Escolha um ambiente **Python 3 / CPU** e clique em **Ambiente de execução > Executar tudo**.
3. Aguarde a leitura dos dados, o treinamento e os gráficos.
4. Na seção **Demonstração**, digite uma mensagem em inglês e clique em **Classificar**. Se o campo interativo não aparecer, execute `classificar("sua mensagem em inglês")` em uma nova célula.

A primeira execução precisa de internet para baixar a base UCI. Sem chaves ou credenciais.
O notebook também usa `data/sms.zip` se executado a partir da raiz deste projeto.
As saídas já incluídas vêm de uma execução local completa. A execução na interface do Colab ainda deve ser conferida pela equipe, com sua conta, antes da apresentação.

## Problema e dados

Classificação binária supervisionada de SMS. Público possível: estudantes e equipes que
pesquisam triagem automática de mensagens. A saída é um rótulo e um escore de spam.
Esse escore não é uma certeza calibrada, e o sistema não bloqueia mensagens.

**SMS Spam Collection**, Almeida e Hidalgo (2011), [UCI](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), [DOI](https://doi.org/10.24432/C5CC84), **CC BY 4.0**.
O ZIP original está incluído com atribuição para permitir execução local sem download.
Arquivo original: **5574 SMS**, sendo 4.827 normais e 747 spams.
Formato: texto TSV, com rótulo e mensagem. Idioma: inglês. Dados históricos.

Após caixa baixa, espaços uniformizados e remoção de duplicatas: **5159** mensagens.
Removemos **415 duplicatas**. Nenhum grupo com rótulos conflitantes foi encontrado.
Verificamos ausências, textos vazios e rótulos inválidos. O código os elimina caso existam.

| Conjunto | Normal | Spam | Total |
|---|---:|---:|---:|
| Treino | 3.162 | 449 | 3.611 |
| Validação | 677 | 97 | 774 |
| Teste | 678 | 96 | 774 |

Divisão estratificada 70/15/15, semente 42. Nenhum texto normalizado idêntico aparece em
mais de uma partição. Vocabulário e IDF aprendidos apenas no treino. A validação seleciona
a época. O teste não ajusta parâmetros nem limiar. Campanhas quase iguais ainda podem
cruzar partições, pois faltam identificadores confiáveis para agrupá-las.

## Representação, arquitetura e treinamento

TF-IDF de palavras com até 3.000 características e `min_df=2`. A execução gerou **2991 posições**.
TF conta ocorrências. IDF reduz o peso de palavras muito comuns. Cada vetor não vazio é
normalizado por L2. Não usamos StandardScaler, tokenização semântica nem embeddings.
O tokenizador padrão usa palavras com dois ou mais caracteres. Pontuação separa palavras
e não vira característica. A ordem das palavras se perde. Termos desconhecidos são ignorados.

**MLP:** 2991 entradas, **16 neurônios ReLU**, **1 saída sigmoide**.
Total: **47,889 parâmetros**. ReLU adiciona não linearidade e sigmoide produz
um escore entre 0 e 1. Perda: entropia cruzada binária com L2 (`alpha=0.001`).
Otimizador Adam, taxa 0,001, lotes de 32, máximo de 40 épocas.
Paramos após 6 épocas sem melhora de 0,0001 no log-loss de validação e restauramos a melhor época.
Uma chamada a `partial_fit` equivale a uma época e preserva o estado de Adam.

Execução registrada: **27 épocas**, melhor época **21**.
Tempo de treinamento e acompanhamento: **1.81 s**, neste ambiente local,
sem incluir importações ou download. O tempo no Colab pode mudar. Nenhum pré-treinamento.
O gráfico de perda mostra entropia cruzada sem o termo L2, separadamente da penalização do treino.

## Baselines e resultados reais

Classe majoritária sempre responde normal. Regressão logística (`C=1`, `max_iter=1000`)
usa exatamente o mesmo TF-IDF. Arquitetura, configurações e limiar 0,5 foram fixados
antes do teste. Não fizemos busca de hiperparâmetros para nenhum modelo.

| Modelo | Acurácia | Precisão spam | Recall spam | F1 spam |
|---|---:|---:|---:|---:|
| Classe majoritária | 0.8760 | 0.0000 | 0.0000 | 0.0000 |
| Regressão logística | 0.9664 | 1.0000 | 0.7292 | 0.8434 |
| Rede neural MLP | 0.9884 | 0.9888 | 0.9167 | 0.9514 |

F1 de spam é a métrica principal porque equilibra precisão e recall na classe minoritária.
Precisão mede a fração de alertas corretos. Recall mede a fração de spams detectados.
Acurácia isolada mascara o fracasso da classe majoritária, que tem F1 spam igual a zero.

Matriz da MLP, linhas = classe real e colunas = previsão:

| Real / previsto | Normal | Spam |
|---|---:|---:|
| Normal | 677 | 1 |
| Spam | 8 | 88 |

A rede melhorou o F1 em **0.1080**, ou **10.80 pontos percentuais**,
frente à regressão logística nesta divisão. O ganho é descritivamente relevante, mas uma
única divisão não prova significância estatística. A regressão levou cerca de
**0.007 s** para treinar. A rede teve custo maior, mas ainda baixo neste
experimento. Escolheríamos a MLP como candidata para uma próxima validação, sem implantação
comercial direta. Outra configuração ou limiar poderia melhorar a baseline.

![Curvas reais de treinamento](resultados/treinamento.png)

![Matriz de confusão real](resultados/matriz_confusao.png)

Exemplos reais, com contatos e números longos mascarados, estão em `resultados/exemplos.json`
e no notebook. Incluímos um acerto e um falso negativo. As causas sugeridas são hipóteses.

## Limitações, ética e melhorias

SMS antigos em inglês não representam WhatsApp brasileiro nem golpes atuais. Spam não é
sinônimo de fraude. O TF-IDF perde contexto e ordem, e os escores não foram calibrados.
Mensagens semelhantes de uma mesma campanha podem inflar a avaliação aleatória.
Falsos positivos podem ocultar mensagens importantes. A demonstração deve usar exemplos
fictícios, sem dados pessoais. Os exemplos exibidos passam por mascaramento automático,
que não garante anonimização perfeita de todo dado presente no corpus público.

Próximos passos: validação temporal e por campanhas, várias sementes, corpus português,
avaliação de vieses e ajuste de limiar usando só validação. Qualquer aplicação exigiria
revisão humana, controles de privacidade e avaliação de mensagens atuais.

## Estrutura e ferramentas

```text
notebooks/SpamCheck.ipynb       Notebook explicado e com saídas reais
src/treinar.py                 Mesmo fluxo como script Python
data/sms.zip                  ZIP original UCI com atribuição
data/README.md                Origem, licença e hash
resultados/                   Métricas, curvas, exemplos e resumo
apresentacao/                 Apresentação de 15 slides
docs/ROTEIRO_APRESENTACAO.md   Fala sugerida e divisão da equipe
docs/GUIA_DE_ESTUDO.md         Conceitos e perguntas para estudar
docs/CHECKLIST_ENTREGA.md      Mapeamento do enunciado e passos finais
requirements.txt              Versões do ambiente de referência
```

## Execução local

Python 3.12 ou superior. A partir da raiz do repositório:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/treinar.py
```

O script imprime métricas e salva arquivos em `resultados/`. Não abra arquivos de modelo
recebidos de desconhecidos. Este projeto refaz o treinamento e não precisa carregar pickle.

Ambiente de referência: Python 3.12.14, NumPy 2.3.5,
pandas 3.1.1, scikit-learn 1.9.1. As versões estão
fixadas no arquivo de requisitos para execução local. O Colab pode usar versões próprias,
com pequenas diferenças nos resultados. As sementes não garantem igualdade entre plataformas.

## Uso declarado de inteligência artificial

ChatGPT/Codex auxiliou no planejamento, elaboração do código, documentação, slides e
execução local de referência. As métricas registradas foram calculadas pelo código.
Os integrantes devem revisar, executar, adaptar e compreender o material. A participação
individual e o domínio da apresentação não podem ser atestados por esta preparação.

## Referências

- Almeida, T.; Hidalgo, J. (2011). SMS Spam Collection. UCI. https://doi.org/10.24432/C5CC84
- Licença dos dados: https://creativecommons.org/licenses/by/4.0/
- TF-IDF: https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction
- MLP: https://scikit-learn.org/stable/modules/neural_networks_supervised.html
- API: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html

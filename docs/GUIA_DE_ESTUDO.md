# Guia de estudo da equipe

Todos devem conseguir executar e explicar o notebook inteiro. A divisão de slides serve
apenas para organizar a fala. Leiam o código e experimentem alterar uma mensagem.

## O fluxo em palavras simples

Recebemos SMS rotulados. Limpamos repetições para não testar uma cópia de uma mensagem
do treino. Separamos treino, validação e teste. O TF-IDF cria um número para cada palavra.
Treinamos referências simples e uma rede pequena. A validação escolhe quando parar.
Só então medimos o desempenho no teste. Examinamos erros e demonstramos uma nova entrada.

## Conceitos que cada integrante precisa explicar

| Conceito | Neste projeto |
|---|---|
| Aprendizado supervisionado | Aprender usando mensagens com respostas conhecidas |
| Classe | Normal = 0, spam = 1 |
| Treino | Dados que atualizam pesos |
| Validação | Dados que escolhem a época, sem atualizar pesos |
| Teste | Dados reservados para avaliar o resultado final |
| Estratificação | Manter a proporção aproximada das classes nas partições |
| Vazamento | Informação do teste influenciar o treinamento ou escolhas |
| TF-IDF | Ponderação numérica de palavras, sem compreender seu significado |
| Normalização L2 | Redimensionar cada vetor não vazio para norma 1 |
| Neurônio | Soma ponderada das entradas mais um viés, seguida de ativação |
| Peso | Número que a rede ajusta para transformar a entrada |
| Viés | Valor adicional que desloca a ativação do neurônio |
| ReLU | Mantém valores positivos e transforma negativos em zero |
| Sigmoide | Converte a saída em escore entre 0 e 1 |
| Perda | Mede o quanto as previsões se afastam dos rótulos |
| Backpropagation | Calcula como cada peso contribui para a perda |
| Adam | Usa gradientes e médias adaptativas para atualizar os pesos |
| Época | Uma passagem pelo conjunto de treino |
| Lote | Grupo de exemplos usado em uma atualização |
| Overfitting | Aprender particularidades do treino e generalizar pior |
| Regularização L2 | Penalizar pesos grandes para reduzir complexidade |
| Early stopping | Parar quando a validação deixa de melhorar |
| Baseline | Referência simples para saber se a rede agrega valor |

## Fórmulas essenciais

- Neurônio: `z = soma(peso × entrada) + viés`.
- ReLU: `max(0, z)`.
- Sigmoide: `1 / (1 + exp(-z))`.
- Perda binária por exemplo: `-[y log(p) + (1-y) log(1-p)]`.
- Precisão: `TP / (TP + FP)`.
- Recall: `TP / (TP + FN)`.
- F1: `2 × precisão × recall / (precisão + recall)`.

TP = spam detectado, FP = normal marcado como spam, FN = spam que passou.
Na rede: TP=88, FP=1, FN=8, TN=677. Portanto precisão=88/89 e recall=88/96.
O valor de F1 está em escala de 0 a 1. Diferença de 0,108 equivale a 10,80 pontos
percentuais quando expressamos o F1 como porcentagem, não a aumento relativo de 10,80%.

## Perguntas prováveis da professora

**Por que não usar só acurácia?** A maioria é normal. Sempre responder normal acerta
87,60% do teste, mas detecta zero spam. O F1 de spam revela isso.

**Por que uma MLP é rede neural?** Há pesos treináveis, uma camada oculta com ativação
não linear e uma camada de saída. Os gradientes da perda orientam a atualização.

**Por que scikit-learn em vez de TensorFlow?** A disciplina pede rede neural, não uma
biblioteca específica. MLPClassifier implementa uma rede feedforward e facilita uma
arquitetura pequena, suficiente para demonstrar os conceitos.

**O TF-IDF é embedding?** Não é embedding semântico. Cada posição corresponde a uma
palavra. Textos com palavras semelhantes compartilham posições, sem aprender significado.

**Por que 16 neurônios?** Escolha prévia de uma rede pequena para CPU e explicação simples.
Não afirmamos que seja o melhor tamanho. Não procuramos a arquitetura ótima.

**Por que validar se já há teste?** Se usássemos o teste para escolher a época,
estaríamos adaptando o modelo ao que deveria ser a prova final.

**Qual é a diferença entre normalização L2 e regularização L2?** A primeira redimensiona
os vetores de entrada. A segunda penaliza pesos grandes da rede. Têm funções diferentes.

**27 ou 21 épocas?** Executamos 27. A melhor perda de validação ocorreu na 21 e
restauramos os pesos dessa época. As seis seguintes não melhoraram o suficiente.

**Por que a regressão tem precisão 1 e F1 menor?** Ela não gerou falsos positivos no
teste, mas deixou passar mais spam. Precisão perfeita não significa detecção perfeita.

**Como sabem que a melhora é significativa?** Não comprovamos significância estatística.
Observamos melhora em uma divisão. Seriam necessárias avaliações adicionais.

**O escore 0,99 é 99% de certeza?** Não podemos afirmar isso. Não calibramos os escores.
Ele é um sinal do modelo, que pode estar confiante e errado.

**Serve para português?** Não foi validado. Os SMS são em inglês. Precisaríamos de
dados representativos em português e uma nova avaliação.

**O sistema detecta qualquer golpe?** Não. Ele classifica padrões de spam do corpus.
Spam e fraude não são equivalentes.

**Por que a rede errou o exemplo com FREE?** Uma palavra não determina a classe.
Uma hipótese é que outras palavras e combinações tenham favorecido normal. Para afirmar
a causa precisaríamos de análise de importância ou de experimentos adicionais.

**A IA fez o trabalho?** A declaração explica o apoio de ChatGPT/Codex. A equipe precisa
estudar, executar e conseguir explicar todas as escolhas, sem esconder esse apoio.

## Exercícios antes da apresentação

1. Localizem `fit_transform` e expliquem por que aparece apenas no treino.
2. Identifiquem onde os pesos são atualizados e onde escolhemos a melhor época.
3. Calculem precisão e recall a partir da matriz, sem consultar as respostas.
4. Digitem duas mensagens fictícias e expliquem o limiar de 0,5.
5. Expliquem por que não devemos mudar a arquitetura depois de olhar o teste e
   continuar tratando esse mesmo teste como evidência independente.

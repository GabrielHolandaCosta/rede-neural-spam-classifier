# Roteiro da apresentação

Sugestão: 12 a 15 minutos incluindo a demonstração. O enunciado recebido não define a duração. Ajustem conforme a professora orientar. Todos devem conhecer todo o notebook.

Gabriel: slides 1–5. Victor: slides 6–10. Paulo: slides 11–15 e demonstração. Essa é uma proposta de divisão, não um registro de participação já realizada.

## Slide 1 — Capa

Gabriel: Nosso projeto se chama SpamCheck. Ele classifica SMS como normal ou spam usando uma rede neural pequena. Este é o trabalho final de Redes Neurais da professora Vitória Freire, UNINASSAU, 6º período, noite. A equipe é Gabriel Holanda, Victor Milito e Paulo Junior. A data de 2 de dezembro é a entrega informada no enunciado. Não temos confirmação de uma data separada para a apresentação.

## Slide 2 — Problema

Gabriel: SMS indesejados disputam a atenção com mensagens importantes. Queremos demonstrar uma triagem automática para pesquisadores ou equipes de comunicação. A entrada é uma mensagem em inglês e a saída é normal ou spam, mais um escore. Por exemplo, uma combinação de palavras relacionadas a prêmio gratuito pode se parecer com os spams vistos no treino. Isso não significa detectar qualquer golpe. O protótipo não envia nem bloqueia SMS.

## Slide 3 — Objetivo

Gabriel: A tarefa é classificação binária supervisionada. Binária significa duas classes, normal e spam. Supervisionada significa aprender com exemplos já rotulados. Nosso objetivo é construir um fluxo completo e verificar se uma pequena rede melhora uma referência simples. O resultado esperado é um notebook que treina, avalia e aceita uma nova mensagem. Não definimos uma meta numérica depois de olhar o teste.

## Slide 4 — Conjunto de dados

Gabriel: Usamos SMS Spam Collection de Almeida e Hidalgo, disponível na UCI com licença CC BY 4.0. O arquivo contém 5.574 mensagens, com 4.827 normais e 747 spams, em formato rótulo, tabulação e texto. O corpus é histórico e em inglês. Depois da limpeza, sobraram 5.159 mensagens, com 12,44% de spam. Essa desproporção torna inadequado depender só da acurácia. Mostramos exemplos curtos ilustrativos aqui. O notebook inclui exemplos reais do teste.

## Slide 5 — Preparação dos dados

Gabriel: Primeiro verificamos ausências, rótulos inválidos e textos vazios. Uniformizamos caixa baixa e espaços. Removemos 415 duplicatas após a limpeza e verificamos rótulos conflitantes, sem encontrar grupos conflitantes. Depois dividimos aproximadamente 70%, 15% e 15% com estratificação. As contagens são 3.611, 774 e 774. Aprendemos o TF-IDF apenas no treino. A normalização L2 pertence ao TF-IDF. Verificamos que textos limpos idênticos não cruzam partições. A ausência de duplicatas exatas não elimina campanhas quase iguais, e assumimos essa limitação.

## Slide 6 — Baseline

Victor: Uma baseline é uma solução simples que serve de comparação. Incluímos duas. A classe majoritária sempre prevê normal. Ela acerta a maioria das mensagens, mas não detecta nenhum spam. A regressão logística aprende pesos para as palavras e faz uma decisão linear usando o mesmo TF-IDF da rede. Fixamos C igual a 1 e usamos até 1.000 iterações. Ela obteve F1 de spam 0,8434 no teste. Não fizemos busca de hiperparâmetros em nenhum modelo. Uma baseline diferente ou ajustada pode alcançar outro resultado.

## Slide 7 — Representação dos dados

Victor: A rede não recebe letras diretamente. Cada mensagem vira um vetor de 2.991 posições, correspondentes às palavras do vocabulário do treino. Permitimos até 3.000, mas min_df igual a 2 deixou 2.991. TF representa a frequência, IDF reduz o peso de palavras muito comuns. Após isso o vetor é normalizado por L2, ficando com norma 1 se não for vazio. Não usamos embeddings semânticos. O tokenizador padrão considera palavras com pelo menos dois caracteres. A pontuação separa palavras e a ordem se perde. Palavras nunca vistas são ignoradas. O exemplo numérico usa valores calculados pelo notebook.

## Slide 8 — Arquitetura escolhida

Victor: Escolhemos uma MLP, uma rede feedforward com uma camada oculta. Cada neurônio faz uma soma ponderada das entradas, adiciona um viés e aplica a ativação. São 2.991 entradas, 16 neurônios ocultos com ReLU e uma saída sigmoide. Há 47.889 parâmetros: 2.991 vezes 16 pesos mais 16 vieses, depois 16 pesos e um viés na saída. A camada oculta permite relações não lineares. O tamanho pequeno foi escolhido antes da avaliação, visando execução rápida em CPU e explicação simples. Não afirmamos que é a arquitetura ótima.

## Slide 9 — Funções e configurações

Victor: ReLU mantém valores positivos e zera negativos, introduzindo não linearidade. A sigmoide produz um escore entre zero e um. A entropia cruzada binária mede os erros, penalizando bastante previsões muito confiantes e incorretas. O Adam atualiza pesos usando gradientes com passos adaptativos. A regularização L2 penaliza pesos grandes. Essa L2 é diferente da normalização L2 dos vetores. Configuramos taxa 0,001, lotes de 32 e alpha 0,001. O limiar de 0,5 é fixo, então escore maior ou igual a 0,5 recebe spam. Não calibramos o escore como probabilidade confiável.

## Slide 10 — Treinamento

Victor: Não usamos modelo pré-treinado. Treinamos no máximo 40 épocas, com parada após seis épocas sem melhora de pelo menos 0,0001 na perda de validação. Na execução foram 27 épocas, mas restauramos o modelo da 21, que teve a melhor validação. O tempo de treino e acompanhamento foi cerca de 1.81 segundos no ambiente local. Importações e download não entram nesse tempo. Os gráficos mostram treino e validação por época, sem o termo L2 na perda exibida. A perda de treino cai continuamente. A validação melhora e depois deixa de melhorar, justificando a parada. O tempo do Colab depende do ambiente.

## Slide 11 — Resultados no teste

Paulo: Nosso teste tem 774 mensagens. A rede acertou 765. Acurácia foi 98,84%, precisão de spam 98,88%, recall 91,67% e F1 0,9514. Escolhemos F1 de spam como métrica principal por equilibrar precisão e recall da classe minoritária. Nesta matriz, as linhas são os rótulos reais e as colunas as previsões. Detectamos 88 spams e deixamos passar 8. Apenas uma mensagem normal recebeu spam. Precisão é 88 dividido por 89 alertas, enquanto recall é 88 dividido por 96 spams reais.

## Slide 12 — Comparação com a baseline

Paulo: A rede alcançou F1 0,9514 e a regressão 0,8434. A diferença é 0,1080, ou 10,80 pontos percentuais se o F1 for expresso em porcentagem. A classe majoritária tem F1 zero, embora sua acurácia seja 87,60%. O ganho observado da rede é relevante nesta divisão, mas não calculamos significância estatística. A regressão treinou em cerca de 0.007 segundo e a rede em 1.81 segundos incluindo acompanhamento. O custo da rede é maior, mas pequeno neste experimento. Escolheríamos a MLP como candidata para a próxima validação, sem colocá-la diretamente em produção. A baseline não passou por busca de hiperparâmetros.

## Slide 13 — Acertos e erros reais

Paulo: Estes exemplos vêm do teste e foram escolhidos depois da avaliação para ilustrar o comportamento, sem ajustar novamente o modelo. No acerto, o texto informal foi rotulado e previsto como normal. No erro, a mensagem sobre downloads gratuitos era spam, mas recebeu normal com escore de spam de cerca de 0,160. Isso mostra que a presença de FREE não garante a resposta. Podemos levantar hipóteses sobre vocabulário ou contexto, mas não afirmar a causa sem outra análise. Contatos e números longos passam por mascaramento na exibição. Os textos completos estão no notebook.

## Slide 14 — Limitações e questões éticas

Paulo: Os dados são SMS históricos em inglês, e não mensagens atuais em português. Não avaliamos subgrupos, calibração ou mudança da frequência de spam. Textos quase iguais de campanhas podem cruzar as partições. O modelo pode esconder mensagens legítimas se alguém o usar para bloqueio automático. Por isso é apenas um protótipo. Não devemos inserir mensagens privadas na demonstração. Melhorias incluem corpus português, separação temporal e por campanha, várias sementes e revisão humana. Declaramos que ChatGPT/Codex auxiliou na elaboração do código e dos materiais. A equipe tem responsabilidade por revisar e compreender tudo.

## Slide 15 — Conclusão e demonstração

Paulo: O objetivo foi alcançado no experimento: construímos um classificador e a MLP superou as referências no F1 de spam. O principal aprendizado é que um bom projeto depende de dados organizados e avaliação honesta, além da arquitetura. Ainda precisamos de dados atuais e avaliações adicionais. Agora vamos abrir o notebook no Colab já executado, mostrar a seção de demonstração e digitar uma mensagem nova em inglês. Usaremos uma mensagem fictícia normal e outra promocional. Vamos interpretar classe, escore e limiar, sem tratar o escore como certeza. Se o campo interativo não aparecer, chamaremos a função classificar em uma célula.

## Demonstração passo a passo

1. Antes da aula, abrir o notebook no Colab e executar tudo. A execução local já está registrada, mas ensaiem no Colab da equipe.
2. Na aula, mostrar rapidamente a limpeza, a divisão, o TF-IDF e a matriz.
3. Na demonstração, digitar `Can we meet for lunch tomorrow?` e classificar.
4. Digitar `Congratulations! You won a free prize. Call now to claim your reward!` e classificar.
5. Dizer a classe prevista e explicar que o escore é comparado a 0,5, sem prometer certeza.
6. Experimentar uma mensagem nova sugerida na aula, em inglês e sem dados pessoais. Aceitar a possibilidade de erro e explicar a limitação.
7. Se o widget não aparecer, executar `classificar("Can we meet for lunch tomorrow?")`.

Não é necessário retreinar durante a fala inteira. Mostrem que o notebook executa e mantenham a sessão preparada para a demonstração. Se perderem a conexão, as saídas salvas ajudam a explicar o experimento, mas não substituem a demonstração ao vivo solicitada.

# Previsão de Preços de Imóveis com Machine Learning
Projeto de regressão para prever preços de imóveis comparando diferentes abordagens de modelagem, transformação de escala no alvo e filtragem de *outliers* no conjunto de treino.

## Visão Geral do Projeto
O objetivo deste projeto é construir um fluxo reprodutível de previsão de preços imobiliários e avaliar como decisões de preparação de dados e escala impactam a performance de diferentes modelos:

**Modelos avaliados:** Regressão Linear, Random Forest e XGBoost.
**Escalas do alvo (`price`):** escala original (`Normal`) vs. transformação logarítmica (`np.log1p` no treino e `np.clip(np.expm1(...), a_min=0)` na previsão).
**Estratégia de treino:** conjunto de treino original vs. conjunto de treino filtrado por quantis (`0.005` a `0.995`) da razão `price / sqft_living`, mantendo o conjunto de teste intacto para avaliação justa.
**Diagnóstico de erros:** inspeção dos 10 maiores erros absolutos (`Erro_Abs`), análise de casos específicos fora da curva e matriz de correlação das principais variáveis.

## Estrutura do Repositório
```text
├── data_set/
│ └── data.csv # Base de dados de imóveis
├── main.ipynb # Notebook principal com análises, modelos e gráficos
└── README.md # Documentação do projeto
```

## Sobre o Dataframe
**Fonte:** [Dataset no Kaggle](https://www.kaggle.com/datasets/rehanliaqat17/houses-prices-dataset/data?select=data.csv)
### Colunas e suas informações
|Colunas|Informação|
| :--- | :--- |
|date|Data da venda do imóvel|
|price|Preço do imóvel|
|bedrooms|Número de quartos|
|bathrooms|Número de banheiros|
|sqft_living|Área interna|
|sqft_lot|Área total|
|floors|Andares|
|waterfront|Indica se o imóvel tem vista para a frente d'água / beira-mar (0 = não, 1 = sim)|
|view|Índice da qualidade da vista do imóvel (escala de 0 a 4)|
|condition|Índice da condição geral de conservação do imóvel (escala de 1 a 5)|
|sqft_above|Área interna acima do nível do solo (excluindo o porão)|
|sqft_basement|Área interna do porão / subsolo|
|yr_built| Ano da construção|
|yr_renovated| Ano da reforma no imóvel |
|street| Rua do imóvel |
|city| Cidade do imóvel |
|statezip|Estado e código postal (CEP) do imóvel|
|country| País do imóvel |

## Metodologia

### Seção 1
Nesta seção é feito o tratamento de dados e engenharia de features. Na coluna date são feitas mudanças em seu tipo de dado, de string para datetime64[us], para que pudessem ser criadas as novas colunas year, month, day e years_since_renovation, que representam respectivamente ano, mês e dia da venda da casa e o período desde a última reforma, também são removidos os imóveis sem preços (price=0). Além dessas, é criada a coluna living_lot_ratio, que contém os valores da razão entre a área útil (interior) pela área do lote. Após isso, são removidas as colunas date, country e street — como o dataframe só tem um país (USA), a coluna country não agrega para o aprendizado de máquina, a coluna date já foi diluída em outras três colunas e, como há mais de 4.000 ruas diferentes, é impraticável aplicar um encoder na coluna street. No bloco seguinte, utilizo pd.get_dummies nas colunas city e statezip.

### Seção 2
Nesta seção é feita a divisão dos dados em treino e teste (80% / 20%, com random_state=42) e a preparação do pipeline para os modelos de aprendizado de máquina. As colunas numéricas contínuas e derivadas (num_cols) são padronizadas com StandardScaler, enquanto as demais variáveis (bin_cols, incluindo as dummies) seguem sem escala (passthrough) por meio de um ColumnTransformer. Em seguida, são treinados e avaliados os modelos de Regressão Linear, Random Forest e XGBoost — primeiro na escala original de price (Normal) e depois com transformação logarítmica no alvo (np.log1p no treino e np.clip(np.expm1(...), a_min=0) nas previsões) — gerando três tabelas com as métricas (R², MAE, MSE e RMSE), uma para cada escala e outra comparando as duas. Após isso, são gerados os gráficos de dispersão entre preço real e previsto e, no final, é feita a análise de erros inspecionando os 10 maiores erros absolutos (Erro_Abs).

### Seção 3
Nesta seção é testado o impacto de remover outliers extremos apenas do conjunto de treino com base na razão entre preço e área construída (y_train / X_train["sqft_living"]), cortando abaixo do percentil 0.5% e acima do percentil 99.5% enquanto X_test e y_test permanecem intocados. Com esse treino filtrado, os modelos de Regressão Linear, Random Forest e XGBoost são treinados novamente nas escalas normal e logarítmica, avaliados com R², MAE, MSE e RMSE, comparados em tabela e analisados por meio de gráficos de dispersão e do ranking dos 10 maiores erros absolutos (Erro_Abs).

### Seção 4
Nesta seção os resultados obtidos com o treino original (df_unificado) e com o treino filtrado (df_unificados_limpos) são unidos por modelo e escala na tabela df_lado_a_lado. Em seguida, são calculadas as diferenças (Delta_R², Delta_MAE, Delta_MSE e Delta_RMSE) para facilitar a comparação direta de quanto o filtro melhorou ou piorou cada métrica em cada abordagem.

### Seção 5
Nesta seção são inspecionadas todas as colunas (exibidas em formato transposto) de registros específicos que se destacaram entre os erros mais altos ([4345, 4347, 4348, 122]). Essa verificação ajuda a entender se os grandes desvios vêm de imóveis com características atípicas ou de possíveis inconsistências no próprio registro.

### Seção 6
Nesta seção é plotado um heatmap com a matriz de correlação linear entre price e um subconjunto de variáveis estruturais e de idade do imóvel (bedrooms, bathrooms, sqft_living, condition e house_age), oferecendo uma visão exploratória rápida das relações lineares mais evidentes na base.

## Detalhes da metodologia

### Tabela de comparação entre os modelos
| Modelo | Escala | R²_Orig | R²_Filt | Delta_R² | MAE_Orig | MAE_Filt | Delta_MAE | MSE_Orig | MSE_Filt | Delta_MSE | RMSE_Orig | RMSE_Filt | Delta_RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Regressão Linear | Normal |0,6949|0,7319|0,0370|120.442,28|105.195,03|-15.247,25|4,54e+10|3,99e+10|-5,50e+09|213.043,17|199.707,80|-13.335,37|
| Regressão Linear | Log |-1,3673|-2,2241|-0,8568|113.579,67|117.073,63|3.493,96|3,52e+11|4,80e+11|1,28e+11|593.456,36|692.568,54 |99.112,18|
| Random Forest | Normal |-1,0545|0,6625|1,7171|143.189,85|110.734,58|-32.455,27|3,06e+11|5,02e+10|-2,56e+11|552.860,69|224.070,65|-328.790,04|
| Random Forest | Log |0,6539|0,6384|-0,0155|112.061,84|111.943,14|-118,70|5,15e+10|5,38e+10|2,30e+09|226.924,82|231.943,74|5.018,93|
| XGBoost | Normal |0,6025|0,6952|0,0927|124.966,16|102.330,67|-22.635,49|5,91e+10|4,54e+10|-1,38e+10|243.187,69|212.948,07|-30.239,63|
| XGBoost | Log |0,7277|0,7098|-0,0179|98.068,02|97.972,89|-95,13|4,05e+10|4,32e+10|2,66e+09|201.260,09|207.766,55|6.506,46|

### Sobre os gráficos das ML's
A linha tracejada em vermelho representa o cenário de previsão exata (quando o valor previsto coincide com o preço real), enquanto os pontos mostram onde cada modelo acertou mais perto ou se afastou — permitindo visualizar rapidamente a dispersão em imóveis mais caros, o efeito da transformação logarítmica e como a filtragem no treino reduz pontos extremos.

### Sobre a análise de erros
Para fazer a análise de erros é criado um dataframe para cada ML e incluindo um separado pela escala (logarítmica ou não), todas as tabelas contém exatamente as colunas com o preço real ('Real'), o preço previsto ('Previsto'), a diferença entre o o real e previsto ('Erro'), o módulo da diferença ('Erro_Abs') e a razão da diferença e o real em porcentagem ('Erro_Pct'). Também é declarada a lista col, para poder serem visualisadas as principais características dos imóveis com erros mais acentuados.

#### Inspeção das linhas 4345, 4347, 4348 e 122

Esta seção é apenas uma breve observação sobre esses imóveis que foram classificados como fora da curva:
- **Linha `4345`:** foge do padrão por ser uma casa de grande porte (4 quartos, 2 banheiros, 244,34 m² / 2.630 pés quadrados de área interna e lote de 1.530,56 m² / 16.475 pés quadrados), porém registrada com um preço muito baixo de US$ 84.350.
- **Linhas `4347` e `4348`:** representam o caso inverso; apesar de terem quantidades de cômodos e áreas internas parecidas com o registro 4345 (um pouco menores), seus preços são bem mais altos do que o padrão para esse porte (US$ 2.110.000 e US$ 2.199.900, respectivamente).
- **Linha `122`:** destaca-se por ser uma mansão com dimensões estruturais muito acima da média da base (7 quartos, 8 banheiros, 13.540 pés quadrados de área interna), o que dificulta a previsão dos modelos, especialmente na regressão linear.
É importante levar em consideração de que pode ser retirado esses casos, porém causaria um efeito falso positivo a menos que tenha a informação dos dados estarem errados não vale a pena retira-los, já que eles não são em si impossíveis de existir.

### Conclusão
A análise do dataset e dos modelos indica que o desempenho das previsões depende diretamente da combinação entre o algoritmo escolhido, a escala do alvo (price) e a presença de valores extremos na base. A filtragem por quantis (0,5% a 99,5%) da razão price / sqft_living aplicada apenas ao treino melhora de forma expressiva os modelos na escala original (Normal) — com destaque para o salto de estabilidade no Random Forest e a redução do MAE na Regressão Linear e no XGBoost — sem contaminar a avaliação no conjunto de teste. Já na transformação logarítmica, o XGBoost apresenta o menor erro absoluto médio (MAE próximo de US$ 98 mil) e o maior R² geral (0,7277), enquanto a Regressão Linear sofre com extrapolação ao reverter a escala com expm1. Por fim, a inspeção individual dos maiores erros reforça que desvios elevados estão ligados tanto a imóveis de altíssimo padrão quanto a descompassos pontuais entre preço e metragem na base original.

## Tecnologias

**Linguagem:** Python<br>
**Bibliotecas:** Pandas, Scikit-Learn, XGBoost, Matplotlib/Seaborn<br>


## Como Executar

Clone este repositório em sua máquina:
```bash
git clone https://github.com/Glauber227/predicao_precos_imoveis.git
```

2. Instale as dependências:
```bash
pip install -r requirements.txt
```
3. Execute o script ou abra o notebook para visualizar as análises e modelos.



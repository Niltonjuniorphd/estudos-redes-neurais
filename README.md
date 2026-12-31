# Estudos de redes neurais

Scripts de estudo sobre redes neurais com Python, TensorFlow e Keras 3.

## Scripts

| Script | Conteúdo |
|---|---|
| [`tf-keras-FashionMNIST.py`](scripts/tf-keras-FashionMNIST.py) | Classificação de imagens do Fashion MNIST com uma rede densa: preparação dos dados, treino, curvas de aprendizado, avaliação e visualização das previsões |
| [`tf-keras-housing.py`](scripts/tf-keras-housing.py) | Regressão do preço de casas no California Housing com uma rede densa: divisão e padronização dos dados, treino, curvas de aprendizado, previsões e avaliação |

## Resultados

### Fashion MNIST

Rede densa com uma camada oculta de 100 neurônios (79.510 parâmetros), treinada por 30 épocas com SGD (taxa de aprendizado 0,01) e semente 42:

| Dados | Loss | Accuracy |
|---|---|---|
| Treino | 0,290 | 89,6% |
| Validação | 0,330 | 88,7% |
| Teste | 0,359 | 87,4% |

Os valores podem variar um pouco conforme o computador e as versões das bibliotecas.

#### Previsões em imagens de teste

![Grade com 15 imagens de teste do Fashion MNIST, com a classe prevista e a classe real de cada uma](image/README/1798474763801.png)

As 15 primeiras imagens do conjunto de teste. Acima de cada uma aparecem a classe prevista, a probabilidade que o modelo atribuiu a ela e a classe real. O título fica verde quando o modelo acerta e vermelho quando erra.

O modelo acertou 14 das 15 imagens. O único erro foi um tênis (*Sneaker*) classificado como sandália (*Sandal*), com 76% de probabilidade. Entre os acertos, a menor probabilidade foi a da primeira camisa (*Shirt*), também com 76%. As calças (*Trouser*) e o vestido (*Dress*) ficaram em praticamente 100%.

A figura e a tabela acima vêm da mesma execução do script.

### California Housing

Regressão do valor mediano das casas (em centenas de milhares de dólares) a partir de 8 atributos padronizados. Rede densa com uma camada oculta de 50 neurônios (501 parâmetros), treinada por 50 épocas com SGD (taxa de aprendizado 0,01) e semente 42:

| Dados | Amostras | MSE |
|---|---|---|
| Treino | 11.610 | 0,315 |
| Validação | 3.870 | 0,334 |
| Teste | 5.160 | 0,320 |

A raiz do MSE de teste é cerca de 0,57, ou seja, um erro típico da ordem de 57 mil dólares. Os valores podem variar um pouco conforme o computador e as versões das bibliotecas.

#### Curvas de aprendizado

![Curvas do MSE de treino e de validação ao longo de 50 épocas no California Housing, com um pico na validação nas primeiras épocas](image/README/california-housing-curvas.png)

O MSE de validação dispara nas primeiras épocas, chegando a cerca de 18 na época 5, enquanto o de treino permanece abaixo de 1. A partir da época 6 as duas curvas ficam próximas, com pequenas oscilações na validação.

#### Previsões em amostras de teste

| Real | Previsto |
|---|---|
| 0,477 | 0,509 |
| 0,458 | 1,456 |
| 5,000 | 4,278 |

A figura e as tabelas acima vêm da mesma execução do script.

## Como instalar

Requer [uv](https://docs.astral.sh/uv/) e Python 3.14 ou superior.

```bash
git clone https://github.com/Niltonjuniorphd/estudos-redes-neurais.git
cd estudos-redes-neurais
uv sync
```

Em máquinas com GPU NVIDIA, instale também as bibliotecas CUDA (cerca de 5 GB), usando o extra `gpu`:

```bash
uv sync --extra gpu
```

Repita a opção `--extra gpu` nos próximos `uv sync`; sem ela, as bibliotecas são removidas.

## Como executar

Os scripts são divididos em células `# %%`. No VS Code, com as extensões Python e Jupyter, selecione o interpretador do `.venv` e execute cada célula com `Shift+Enter`.

O dataset é baixado automaticamente na primeira execução. Não é necessário ter GPU: os scripts usam a GPU quando o TensorFlow a detecta e, caso contrário, usam a CPU. O dispositivo detectado é exibido no início da execução.

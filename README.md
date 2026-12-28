# Estudos de redes neurais

Scripts de estudo sobre redes neurais com Python, TensorFlow e Keras 3.

## Scripts

| Script | Conteúdo |
|---|---|
| [`tf-keras-FashionMNIST.py`](scripts/tf-keras-FashionMNIST.py) | Classificação de imagens do Fashion MNIST com uma rede densa: preparação dos dados, treino, curvas de aprendizado, avaliação e visualização das previsões |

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

O modelo acertou 14 das 15 imagens. O único erro foi um tênis (*Sneaker*) classificado como sandália (*Sandal*), com 70% de probabilidade. Entre os acertos, a menor probabilidade foi a da primeira camisa (*Shirt*), com 65%. As calças (*Trouser*) e o vestido (*Dress*) ficaram entre 99% e 100%.

A figura foi gerada em um treino diferente do da tabela acima, por isso as probabilidades podem não ser exatamente as mesmas ao executar o script.

## Como instalar

Requer [uv](https://docs.astral.sh/uv/) e Python 3.14 ou superior.

```bash
git clone https://github.com/Niltonjuniorphd/estudos-redes-neurais.git
cd estudos-redes-neurais
uv sync
```

## Como executar

Os scripts são divididos em células `# %%`. No VS Code, com as extensões Python e Jupyter, selecione o interpretador do `.venv` e execute cada célula com `Shift+Enter`.

O dataset é baixado automaticamente na primeira execução. Não é necessário ter GPU.

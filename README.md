# Estudos de redes neurais

Scripts de estudo sobre redes neurais com Python, TensorFlow e Keras 3.

## Scripts

| Script | Conteúdo |
|---|---|
| [`tf-keras-FashionMNIST.py`](scripts/tf-keras-FashionMNIST.py) | Classificação de imagens do Fashion MNIST com uma rede densa: preparação dos dados, treino, curvas de aprendizado, avaliação e visualização das previsões |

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

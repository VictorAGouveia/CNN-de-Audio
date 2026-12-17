
# Pruning e Quantização de uma CNN para Reconhecimento de Comandos de Voz

Projeto da 3ª Unidade da disciplina **Inteligência Artificial (DCA3606 · UFRN)** — Tema 4: *Otimização e Eficiência Computacional*.

| Alunos | Matrícula |
| --- | --- |
| César Henrique Tittoto Melo | 20210061615 |
| Deyvid Alexandre Nunes de Macedo | 20230029811 |
| Victor de Alcantara Gouveia | 20220017835 |

## Sobre o Projeto
Este notebook avalia experimentalmente estratégias de compressão de redes neurais aplicadas a uma CNN compacta para *keyword spotting* (classificação de 10 comandos de voz do dataset **Google Speech Commands v0.02** via espectrogramas log-Mel):

- **Baseline:** Modelo original em FP32.
- **Pruning:** Poda não estruturada global (L1) em 50% e 80% com *fine-tuning*.
- **Quantização:** INT8 estática pós-treinamento (PTQ) e dinâmica.
- **Combinado:** Pruning + Quantização.

As configurações são comparadas em condições equivalentes (CPU com 1 thread) quanto a acurácia, F1-macro, tamanho em disco, latência, throughput e uso de memória.

---

## Como Executar

### Opção 1: Google Colab (Recomendado)
1. Acesse o [Google Colab](https://colab.research.google.com/) e faça o upload do arquivo `.ipynb`.
2. Ative a GPU para acelerar o treinamento em:  
   **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU (ex.: T4)**.
3. Execute todas as células em ordem (**Ambiente de execução → Executar tudo**).

> **Nota:** A biblioteca `soundfile` é instalada automaticamente na primeira célula. O dataset (~2,3 GB) é baixado, extraído e salvo em cache (`.pt`) no diretório `/content/` durante a execução.

### Opção 2: Execução Local
1. Instale as dependências necessárias (Python 3):
   ```bash
   pip install torch torchaudio numpy pandas matplotlib scikit-learn soundfile jupyter

```

2. No notebook, ajuste os caminhos `DATA_ROOT`, `OUT_DIR`, `TAR_PATH` e `CACHE` (definidos por padrão em `/content/`) para diretórios locais.
3. Inicie o Jupyter e execute as células sequencialmente:
```bash
jupyter notebook

```



---

## Estrutura do Notebook

1. Definição do problema, objetivos e hipóteses
2. Fundamentação teórica
3. Ambiente e configuração global
4. Download e extração do dataset (*Speech Commands v0.02*)
5. Pré-processamento (espectrogramas log-Mel e normalização)
6. Arquitetura da CNN, treinamento e otimizações (pruning e quantização)
7. Benchmark, comparação de resultados e discussão crítica

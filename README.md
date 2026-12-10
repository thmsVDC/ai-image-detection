# Detecção de imagens geradas por IA: detectores e ensembles

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

Este projeto compara cinco detectores de imagens sintéticas do estado da arte e testa se combinar as pontuações deles em um ensemble melhora a detecção. Ele também mede quanto o desempenho muda quando a mesma imagem é redimensionada.

O código é a base experimental do Trabalho de Conclusão de Curso de Engenharia de Software do Inatel (2026) *"Análise Experimental da Generalização e de Ensembles de Detectores de Imagens Sintéticas"*.

```text
CommunityForensics-Eval ──► 1.650 imagens × 4 resoluções ──► 5 detectores ──► 7 ensembles ──► métricas
```

## Sumário

- [Principais resultados](#principais-resultados)
- [Como o experimento funciona](#como-o-experimento-funciona)
- [Detectores](#detectores)
- [Estratégias de ensemble](#estratégias-de-ensemble)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como rodar](#como-rodar)
- [Arquivos de resultado](#arquivos-de-resultado)
- [Como adicionar um detector](#como-adicionar-um-detector)
- [Limitações](#limitações)
- [Referências](#referências)
- [Autores](#autores)
- [Licença](#licença)

## Principais resultados

Resultados na resolução original, com limiar 0,5 (1.650 imagens: 900 sintéticas e 750 reais). A tabela completa, com as quatro resoluções, está em [`results/metrics_by_resolution.csv`](results/metrics_by_resolution.csv).

| Modelo | F1-score | AUC-ROC | Recall | Especificidade |
|---|---:|---:|---:|---:|
| **Ensemble (percentil 75)** | **0,913** | 0,945 | 0,968 | 0,819 |
| B-Free | 0,895 | 0,957 | 0,851 | 0,940 |
| NPR | 0,887 | 0,907 | 0,977 | 0,731 |
| Ensemble (média) | 0,868 | **0,977** | 0,771 | **0,993** |
| Ensemble (mediana) | 0,863 | 0,964 | 0,768 | 0,987 |
| SPAI | 0,762 | 0,824 | 0,757 | 0,724 |
| UnivFD | 0,530 | 0,724 | 0,371 | 0,965 |
| CNNDetection | 0,158 | 0,718 | 0,086 | 1,000 |

O que os números mostram:

- **O ensemble supera o melhor detector isolado.** O percentil 75 dos cinco scores teve o maior F1 (0,913), acima do B-Free (0,895). Quase todos os falsos positivos dele estão nas fotos do FFHQ (veja [Limitações](#limitações)).
- **A média é o ensemble mais conservador.** Ela teve a maior AUC-ROC (0,977) e errou só 5 das 750 imagens reais, mas deixou passar 23% das sintéticas no limiar 0,5.
- **Redimensionar para 256×256 derruba a maioria dos detectores.** O F1 do B-Free cai de 0,895 para 0,672 e o do SPAI de 0,762 para 0,390. O NPR quase não muda (0,887 para 0,878), mas isso acontece porque o adaptador dele já redimensiona toda imagem para 256×256 antes da inferência.
- **Os detectores mais antigos não generalizam para geradores atuais.** CNNDetection e UnivFD foram treinados com imagens de GAN e reconhecem só 9% e 37% das sintéticas, respectivamente.
- **Em 1024×1024, B-Free e média ficam praticamente empatados** (F1 de 0,939 e 0,937).

![F1-score por detector e resolução](results/figures/f1_por_modelo_e_resolucao.png)

Outras figuras (AUC por resolução, recall por gerador, falsos positivos por fonte) estão em [`results/figures/`](results/figures/) e são geradas pelo notebook [`notebooks/analysis_results.ipynb`](notebooks/analysis_results.ipynb).

## Como o experimento funciona

1. **Amostragem.** O [`run.py`](run.py) lê o split `CompEval` do [CommunityForensics-Eval](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval) em streaming, embaralha com semente fixa (`seed=42`) e preenche uma amostra balanceada:
   - 900 imagens sintéticas: 100 de cada um de 9 geradores (DF-GAN, GALIP, DALL·E 2, DALL·E 3, FLUX.1-dev, Imagen 3, Midjourney v6.1, Kandinsky 2.2 e Stable Cascade);
   - 750 imagens reais: 250 de cada fonte (COCO, FFHQ e LAION).
2. **Resoluções.** Cada imagem é avaliada em quatro versões: original, 256×256, 512×512 e 1024×1024. O redimensionamento usa filtro Lanczos, e a imagem é salva em PNG para não introduzir compressão JPEG.
3. **Detecção.** Os cinco detectores pontuam cada versão com um score entre 0 e 1.
4. **Ensemble.** Os cinco scores são combinados de sete formas (média, mediana, percentis 75 e 90, máximo, mínimo e votação).
5. **Métricas.** O [`analyze_results.py`](analyze_results.py) aplica o limiar 0,5 e calcula matriz de confusão, acurácia, precisão, recall, especificidade, F1-score e AUC-ROC para cada detector e ensemble em cada resolução.

O experimento grava uma linha por imagem e resolução assim que termina a inferência. Se a execução for interrompida, basta rodar de novo: o script lê o CSV, recupera as cotas já preenchidas e continua de onde parou.

## Detectores

| Detector | Abordagem | Pré-processamento no adaptador | Código original |
|---|---|---|---|
| CNNDetection | ResNet-50 treinada em ProGAN com aumento de blur e JPEG | Normalização ImageNet, sem corte | [PeterWang512/CNNDetection](https://github.com/PeterWang512/CNNDetection) |
| UnivFD | Atributos do CLIP ViT-L/14 com classificador linear | Recorte central 224×224 | [WisconsinAIVision/UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) |
| NPR | ResNet-50 sobre a relação entre pixels vizinhos, que expõe artefatos de upsampling | Redimensiona para 256×256 | [chuangchuangtan/NPR-DeepfakeDetection](https://github.com/chuangchuangtan/NPR-DeepfakeDetection) |
| B-Free | DINOv2 treinado para evitar vieses de conteúdo e de formato | Média de 5 recortes 504×504 | [grip-unina/B-Free](https://github.com/grip-unina/B-Free) |
| SPAI | Aprendizado espectral, funciona em qualquer resolução | Imagem inteira, com borda se for menor que o tamanho mínimo | [mever-team/spai](https://github.com/mever-team/spai) |

Cada adaptador fica em [`src/detection/`](src/detection/), herda a interface `Detector` e devolve um score entre 0 e 1 (sigmoide da saída do modelo). Quanto maior o score, maior a evidência de que a imagem é sintética. O score não é uma probabilidade calibrada.

O código de cada detector entra como submódulo Git em `external/`, sem alterações. Os adaptadores carregam os módulos necessários direto desses submódulos.

## Estratégias de ensemble

As estratégias ficam em [`src/aggregation/score_aggregators.py`](src/aggregation/score_aggregators.py). Com cinco detectores e limiar 0,5, várias delas equivalem a uma regra de votação:

| Estratégia | Marca a imagem como sintética quando |
|---|---|
| Máximo | pelo menos 1 dos 5 detectores marca |
| Percentil 75 | pelo menos 2 dos 5 detectores marcam |
| Mediana | pelo menos 3 dos 5 detectores marcam (mesmo resultado da votação da maioria) |
| Votação da maioria | pelo menos 3 dos 5 detectores marcam |
| Mínimo | os 5 detectores marcam |
| Percentil 90 | o valor interpolado entre o maior e o segundo maior score passa de 0,5 |
| Média | a média dos 5 scores passa de 0,5 |

A AUC-ROC de cada estratégia não depende do limiar, por isso mediana e votação podem ter AUCs diferentes mesmo com a mesma matriz de confusão.

## Estrutura do repositório

```text
tcc_repository/
├── run.py                        # amostra o dataset e roda os detectores nas 4 resoluções
├── analyze_results.py            # transforma os scores em métricas
├── src/
│   ├── config.py                 # caminhos dos submódulos e dos pesos
│   ├── detection/                # um adaptador por detector (interface Detector)
│   └── aggregation/              # estratégias de ensemble
├── external/                     # submódulos com o código original dos detectores
├── weights/                      # pesos pré-treinados (baixados, fora do Git)
├── results/
│   ├── experiment_resolution.csv # scores por imagem e resolução
│   ├── metrics_by_resolution.csv # métricas por detector, ensemble e resolução
│   └── figures/                  # gráficos gerados pelo notebook
├── notebooks/
│   └── analysis_results.ipynb    # tabelas e gráficos a partir dos CSVs
├── tests/                        # testes das estratégias de ensemble
├── Makefile                      # atalhos de configuração e execução (Windows)
└── requirements.txt
```

## Como rodar

### Requisitos

- Python 3.11 ou mais novo
- Git
- GPU NVIDIA com CUDA (recomendado). Sem GPU, os detectores rodam na CPU, mas a execução completa leva muito tempo, porque são 5 modelos × 1.650 imagens × 4 resoluções.

### Windows (com `make`)

O `Makefile` usa o `cmd.exe`, então os atalhos funcionam no Windows:

```powershell
git clone --recursive https://github.com/Inatel-TCC-ML/tcc_repository.git
cd tcc_repository
make setup     # cria a .venv, baixa os submódulos, instala as dependências e baixa os pesos
make run       # roda o experimento e grava results/experiment_resolution.csv
make metrics   # gera results/metrics_by_resolution.csv
make test      # roda os testes
```

Use `make help` para ver todos os comandos.

### Linux e macOS

```bash
git clone --recursive https://github.com/Inatel-TCC-ML/tcc_repository.git
cd tcc_repository
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

mkdir -p weights
curl -L -o weights/blur_jpg_prob0.5.pth "https://www.dropbox.com/s/2g2jagq2jn1fd0i/blur_jpg_prob0.5.pth?dl=1"
curl -L -o weights/BFREE_dino2reg4.zip "https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip"
unzip weights/BFREE_dino2reg4.zip -d weights && rm weights/BFREE_dino2reg4.zip

python run.py
python analyze_results.py
python -m pytest -q
```

### Pesos dos modelos

| Detector | Onde fica | Como obter |
|---|---|---|
| CNNDetection | `weights/blur_jpg_prob0.5.pth` | `make weights` ou o `curl` acima |
| B-Free | `weights/BFREE_dino2reg4/` | `make weights` ou o `curl` acima |
| SPAI | `weights/spai.pth` | download manual pelo [link oficial](https://drive.google.com/file/d/1vvXmZqs6TVJdj8iF1oJ4L_fcgdQrp_YI/view?usp=sharing) |
| UnivFD | `external/UniversalFakeDetect/pretrained_weights/fc_weights.pth` | já vem no submódulo |
| NPR | `external/NPR-DeepfakeDetection/NPR.pth` | já vem no submódulo |

O backbone CLIP do UnivFD é baixado automaticamente na primeira execução.

### Problemas comuns

- **O submódulo CNNDetection não baixa.** Ele está configurado com URL SSH. Sem chave SSH no GitHub, rode uma vez:

  ```bash
  git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive
  ```

- **O pip não encontra `torch==...+cu132`.** As versões do PyTorch com CUDA ficam no índice do próprio PyTorch, não no PyPI. Instale com:

  ```bash
  pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
  ```

### Configurar o experimento

Os geradores, o número de imagens por gerador e fonte, as resoluções e a semente ficam em constantes no início do [`run.py`](run.py) (`FAKE_MODELS`, `REAL_SOURCES`, `RESOLUTIONS`, `RANDOM_SEED`). Os nomes dos geradores precisam coincidir com a coluna `model_name` do dataset.

### Explorar os gráficos

Abra [`notebooks/analysis_results.ipynb`](notebooks/analysis_results.ipynb), selecione o kernel da `.venv` e execute todas as células. As figuras aparecem no notebook e são salvas em `results/figures/`.

## Arquivos de resultado

### `experiment_resolution.csv`

Uma linha por imagem e resolução: 6.600 linhas (1.650 imagens × 4 resoluções).

| Coluna | Significado |
|---|---|
| `Indice_Dataset` | Posição da imagem no dataset embaralhado. Permite comparar a mesma imagem entre resoluções. |
| `Imagem` | Nome do arquivo no dataset. |
| `Tipo_Label` | Rótulo verdadeiro: `Fake` ou `Real`. |
| `Modelo_Gerador` | Gerador que criou a imagem sintética. |
| `Fonte_Real` | Fonte da imagem real: COCO, FFHQ ou LAION. |
| `Arquitetura` | Categoria do gerador no dataset: `GAN`, `LatDiff`, `Commercial` ou `Other`. |
| `Resolução` | `original`, `256x256`, `512x512` ou `1024x1024`. |
| Uma coluna por detector | Score individual entre 0 e 1. |
| `Média`, `Mediana`, `Percentil 75`, `Percentil 90`, `Máximo`, `Mínimo` | Score de cada estratégia de ensemble. |
| `Votação da Maioria` | Proporção de detectores com score maior ou igual a 0,5. |

O CSV tem uma imagem da fonte RAISE. O `analyze_results.py` a exclui das métricas porque uma imagem não representa a fonte.

### `metrics_by_resolution.csv`

Uma linha por detector ou ensemble em cada resolução. É o arquivo usado nas tabelas e gráficos.

| Coluna | Significado |
|---|---|
| `Resolução` | Condição de tamanho avaliada. |
| `Tipo` | `Detector individual` ou `Ensemble`. |
| `Modelo` | Nome do detector ou da estratégia de ensemble. |
| `Threshold` | Limiar de classificação. Score maior ou igual a 0,5 é classificado como sintético. |
| `Amostras`, `Fakes`, `Reais` | Tamanho e composição do conjunto avaliado. |
| `TP`, `FP`, `FN`, `TN` | Matriz de confusão, com "sintética" como classe positiva. |
| `Acurácia` | Proporção de classificações corretas. |
| `Precisão` | Entre as imagens marcadas como sintéticas, quantas eram de fato sintéticas. |
| `Recall` | Entre as imagens sintéticas, quantas foram detectadas. |
| `Especificidade` | Entre as imagens reais, quantas foram reconhecidas como reais. |
| `F1-score` | Média harmônica entre precisão e recall. |
| `AUC-ROC` | Capacidade de separar reais e sintéticas, independente do limiar. |

Para comparar os modelos, olhe recall e especificidade juntos: recall alto com especificidade baixa significa muitas imagens reais acusadas de serem sintéticas. Use a AUC-ROC para avaliar a separação geral dos scores e o F1-score para avaliar a decisão prática com o limiar 0,5.

## Como adicionar um detector

1. Crie um adaptador em `src/detection/` que herde de `Detector` ([`base.py`](src/detection/base.py)) e implemente a propriedade `name` e o método `predict(image_path) -> float`, devolvendo um score entre 0 e 1.
2. Coloque os caminhos do código e dos pesos em [`src/config.py`](src/config.py) e, se houver repositório oficial, adicione-o como submódulo em `external/`.
3. Exporte a classe em [`src/detection/__init__.py`](src/detection/__init__.py).
4. Inclua o detector em `create_detectors()` no [`run.py`](run.py) e o nome dele em `DETECTOR_COLUMNS` no [`analyze_results.py`](analyze_results.py).

## Limitações

- **Limiar fixo.** Todos os detectores e ensembles usam limiar 0,5, sem calibração. Os scores de detectores diferentes não estão na mesma escala, então um limiar ajustado por modelo pode mudar a ordem da tabela.
- **Possível viés de formato.** Todas as imagens sintéticas da amostra são PNG. As reais do COCO são JPEG, as do LAION são quase todas JPEG e as do FFHQ são PNG. Na resolução original, NPR e SPAI marcam como sintéticas 78% e 57% das fotos reais do FFHQ, contra no máximo 10% das do COCO, e 123 dos 136 falsos positivos do ensemble pelo percentil 75 também estão no FFHQ. Parte do acerto pode vir do formato do arquivo, e não do conteúdo da imagem.
- **Pré-processamentos diferentes.** Cada adaptador segue o pré-processamento do código original (recorte, redimensionamento ou múltiplos recortes), então o efeito da resolução não é o mesmo para todos os detectores.
- **Uma única amostra.** O experimento usa 1.650 imagens, 9 geradores e uma semente. Os resultados não têm repetições nem intervalos de confiança neste repositório.

## Referências

**Dataset**

- J. Park e A. Owens. *Community Forensics: Using Thousands of Generators to Train Fake Image Detectors*. CVPR, 2025. [Dataset no Hugging Face](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval). O uso é acadêmico e não comercial, conforme a licença do dataset.

**Detectores**

- S.-Y. Wang, O. Wang, R. Zhang, A. Owens e A. A. Efros. *CNN-Generated Images Are Surprisingly Easy to Spot... for Now*. CVPR, 2020.
- U. Ojha, Y. Li e Y. J. Lee. *Towards Universal Fake Image Detectors That Generalize Across Generative Models*. CVPR, 2023.
- C. Tan, H. Liu, Y. Zhao, S. Wei, G. Gu, P. Liu e Y. Wei. *Rethinking the Up-Sampling Operations in CNN-Based Generative Network for Generalizable Deepfake Detection*. CVPR, 2024.
- F. Guillaro, G. Zingarini, B. Usman, A. Sud, D. Cozzolino e L. Verdoliva. *A Bias-Free Training Paradigm for More General AI-Generated Image Detection*. CVPR, 2025.
- D. Karageorgiou, S. Papadopoulos, I. Kompatsiaris e E. Gavves. *Any-Resolution AI-Generated Image Detection by Spectral Learning*. CVPR, 2025.

Cada detector mantém a licença do seu repositório original, nos submódulos em `external/`.

## Autores

Trabalho de Conclusão de Curso de Engenharia de Software do Inatel, 2026.

| Nome | GitHub |
|---|---|
| João Marcos Cassemiro Delfino | [@JmCassemiro](https://github.com/JmCassemiro) |
| Pedro Vilas Boas Vasconcelos | [@PedroVilasBoasVasconcelos](https://github.com/PedroVilasBoasVasconcelos) |
| Thomas Victor Dias Carvalho | [@thmsVDC](https://github.com/thmsVDC) |

**Orientador:** Prof. Me. Marcelo Vinícius Cysneiros Aragão ([@marcelovca90](https://github.com/marcelovca90))

## Licença

O código deste repositório está sob a [licença MIT](LICENSE).

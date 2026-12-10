# AI Image Detection

Experimental evaluation of AI-generated image detectors and fixed-score ensembles across image generators and input resolutions.

This repository contains the experimental implementation of the Software Engineering undergraduate thesis *Análise Experimental da Generalização e de Ensembles de Detectores de Imagens Sintéticas*, approved at the National Institute of Telecommunications (Inatel), Brazil, on December 2, 2026.

## Overview

The study investigates two questions: how well pre-trained detectors generalize across image generators and resolutions, and whether combining their scores improves detection. Five detectors and seven fixed aggregation strategies are evaluated under the same experimental conditions, without additional training.

The pipeline uses interchangeable detector adapters and aggregation rules, making it possible to extend the experiment without changing its main evaluation flow.

## Experimental design

| Component | Configuration |
| --- | --- |
| Dataset | [CommunityForensics-Eval](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval), CompEval split |
| Sample | 1,650 images: 900 synthetic and 750 real |
| Synthetic sources | 9 generators, 100 images each |
| Real sources | COCO, FFHQ and LAION, 250 images each |
| Input resolutions | Original, 256 × 256, 512 × 512 and 1024 × 1024 |
| Detectors | 5 pre-trained models |
| Aggregation strategies | 7 fixed rules |
| Decision threshold | 0.5 |
| Sampling seed | 42 |

Synthetic images originate from DFGAN, GALIP, DALL-E 2, DALL-E 3, FLUX-dev, Imagen 3, Kandinsky 2.2, Midjourney V6.1 and Stable Cascade.

### Pipeline

```mermaid
flowchart TD
    A[CommunityForensics-Eval] --> B[Quota-based sampling]
    B --> C[RGB conversion and four input resolutions]
    C --> D[Five pre-trained detector adapters]
    D --> E[Individual scores]
    E --> F[Seven aggregation rules]
    E --> G[Evaluation]
    F --> G
    G --> H[CSV results and figures]
```

Images are sampled from the streaming dataset using deterministic shuffling (seed 42, buffer size 100). Each image is converted to RGB and evaluated at its original dimensions and three square resolutions using Lanczos interpolation. Temporary PNG files avoid introducing additional lossy compression artifacts; existing artifacts are not removed.

Every detector applies its own internal preprocessing and returns a score between 0 and 1. Higher scores indicate stronger evidence of synthetic content; they are not calibrated probabilities. Individual and aggregated scores are classified as synthetic at a threshold of 0.5 or above.

The evaluation measures accuracy, precision, recall, specificity, F1-score and AUC-ROC. The thesis additionally reports 95% confidence intervals using 2,000 paired, class-stratified bootstrap resamples and exact McNemar tests for selected method comparisons. These statistical analyses use recorded predictions rather than rerunning inference.

## Detection models

| Detector | Approach | Internal preprocessing |
| --- | --- | --- |
| [CNNDetection](https://github.com/PeterWang512/CNNDetection) | ResNet-50 trained on ProGAN images | Full image with ImageNet normalization |
| [UnivFD](https://github.com/WisconsinAIVision/UniversalFakeDetect) | CLIP ViT-L/14 features and a linear classifier | 224 × 224 center crop |
| [NPR](https://github.com/chuangchuangtan/NPR-DeepfakeDetection) | Neighboring pixel relationships | Resize to 256 × 256 |
| [B-Free](https://github.com/grip-unina/B-Free) | DINOv2-based bias-reduction approach | Five 504 × 504 crops; small images are repeated when needed |
| [SPAI](https://github.com/mever-team/spai) | Spectral learning | Padding to the minimum input size when needed |

Each detector is integrated through an adapter in `src/detection/`. Original implementations are included as Git submodules in `external/`.

## Ensemble strategies

The five scores are combined independently using seven fixed rules:

| Strategy | Definition |
| --- | --- |
| Mean | Arithmetic mean of the scores |
| Median | Middle score after sorting |
| 75th percentile (P75) | Fourth score in ascending order |
| 90th percentile (P90) | Linear interpolation between the two highest scores |
| Maximum | Highest score |
| Minimum | Lowest score |
| Majority voting | Proportion of detectors predicting synthetic content |

With five detectors and a threshold of 0.5, median and majority voting produce identical binary decisions but can yield different AUC-ROC values.

## Results

### Original resolution

Results for the 1,650-image sample at the fixed decision threshold of 0.5 (AUC-ROC is threshold-independent).

| Method | F1-score | AUC-ROC | Recall | Specificity |
| --- | ---: | ---: | ---: | ---: |
| P75 | **91.3%** | 94.5% | 96.8% | 81.9% |
| B-Free | 89.5% | 95.7% | 85.1% | 94.0% |
| NPR | 88.7% | 90.7% | 97.7% | 73.1% |
| Mean | 86.8% | **97.7%** | 77.1% | 99.3% |
| P90 | 86.5% | 94.7% | 100.0% | 62.5% |
| Median | 86.3% | 96.4% | 76.8% | 98.7% |
| Majority voting | 86.3% | 96.7% | 76.8% | 98.7% |
| Maximum | 84.3% | 90.8% | 100.0% | 55.5% |
| SPAI | 76.2% | 82.4% | 75.7% | 72.4% |
| UnivFD | 53.0% | 72.4% | 37.1% | 96.5% |
| CNNDetection | 15.8% | 71.8% | 8.6% | 100.0% |
| Minimum | 7.7% | 85.2% | 4.0% | 100.0% |

### Effect of input resolution

| Method | Original | 256 × 256 | 512 × 512 | 1024 × 1024 |
| --- | ---: | ---: | ---: | ---: |
| NPR | 88.7% | **87.8%** | **88.4%** | 88.8% |
| B-Free | 89.5% | 67.2% | 81.6% | **93.9%** |
| Mean | 86.8% | 44.4% | 66.9% | 93.7% |
| P75 | **91.3%** | 68.8% | 81.5% | 90.2% |
| P90 | 86.5% | 84.9% | 85.7% | 79.6% |

Values are F1-scores for selected methods (thesis, Table IV).

![F1-score by detector and resolution](results/figures/f1_por_modelo_e_resolucao.png)

### Key findings

- Fixed aggregation rules provide occasional gains but do not consistently outperform the best individual detector.
- At original resolution, P75 improves F1-score over B-Free by 1.8 percentage points (95% bootstrap CI: 0.2 to 3.6 points), with lower specificity.
- The mean achieves AUC-ROC of 97.7% at original resolution and 98.7% at 1024 × 1024. Better class separation does not necessarily imply better classification at the fixed threshold.
- NPR has the most stable F1-score across resolutions (87.8–88.8%), although its internal resizing and false positives on real images must be considered.
- B-Free achieves the highest individual F1-score at original and 1024 × 1024 resolutions, but performance declines at smaller input sizes.
- At 512 × 512, P90 reduces recall variation across generators relative to NPR while reducing overall specificity to 60.3%.

Complete results are available in [`results/metrics_by_resolution.csv`](results/metrics_by_resolution.csv). Additional figures can be found in [`results/figures/`](results/figures/).

## Getting started

### Requirements

- Python 3.11 or later
- Git
- GNU Make for the Windows shortcuts
- NVIDIA GPU with CUDA recommended; CPU inference is possible but substantially slower

### Windows

The existing Makefile uses `cmd.exe` for its commands.

```powershell
git clone --recursive https://github.com/thmsVDC/ai-image-detection.git
cd ai-image-detection
make setup
make run
make metrics
make test
```

Run `make help` to list available targets. The full experiment evaluates 6,600 image-resolution pairs with five detectors.

### Linux and macOS

```bash
git clone --recursive https://github.com/thmsVDC/ai-image-detection.git
cd ai-image-detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the required weights before running the experiment:

```bash
mkdir -p weights
curl -L -o weights/blur_jpg_prob0.5.pth 'https://www.dropbox.com/s/2g2jagq2jn1fd0i/blur_jpg_prob0.5.pth?dl=1'
curl -L -o weights/BFREE_dino2reg4.zip 'https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip'
unzip weights/BFREE_dino2reg4.zip -d weights/
```

| Detector | Weights |
| --- | --- |
| CNNDetection | `weights/blur_jpg_prob0.5.pth` |
| B-Free | `weights/BFREE_dino2reg4/` |
| SPAI | `weights/spai.pth` — [manual download](https://drive.google.com/file/d/1vvXmZqs6TVJdj8iF1oJ4L_fcgdQrp_YI/view?usp=sharing) |
| UnivFD | `external/UniversalFakeDetect/pretrained_weights/fc_weights.pth` |
| NPR | `external/NPR-DeepfakeDetection/NPR.pth` |

The UnivFD CLIP backbone is downloaded on first use.

```bash
python run.py
python analyze_results.py
python -m pytest -q
```

### Troubleshooting

If the CNNDetection submodule requires SSH authentication, use HTTPS instead:

```bash
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive
```

If the pinned CUDA 13.2 PyTorch package cannot be found, the original setup documentation specifies the following package index (requires a compatible environment):

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

### Configuration and resuming

Sampling quotas, generator names, resolutions and the random seed are defined in `run.py` (`FAKE_MODELS`, `REAL_SOURCES`, `RESOLUTIONS`, `RANDOM_SEED`). Generator names must match the dataset metadata.

The experiment saves scores incrementally to CSV. Restarting the script resumes from recorded results. Use a separate results file or preserve the existing results before changing the experimental configuration.

## Repository structure

```text
ai-image-detection/
├── run.py
├── analyze_results.py
├── src/
│   ├── config.py
│   ├── detection/             # Detector adapters
│   └── aggregation/           # Score aggregation rules
├── external/                  # Upstream detector submodules
├── weights/                   # Downloaded pre-trained weights
├── results/
│   ├── experiment_resolution.csv
│   ├── metrics_by_resolution.csv
│   └── figures/
├── notebooks/
│   └── analysis_results.ipynb
├── tests/
├── Makefile
└── requirements.txt
```

## Results and reproducibility

| File | Contents |
| --- | --- |
| `results/experiment_resolution.csv` | Per-image scores, metadata, labels and aggregation outputs at each resolution |
| `results/metrics_by_resolution.csv` | Confusion matrix counts and evaluation metrics per method and resolution |
| `notebooks/analysis_results.ipynb` | Tables and plots generated from stored scores |
| `results/figures/` | Experiment visualizations |

The analyzed sample contains 6,600 image-resolution records. An extra RAISE image in the raw results is excluded from the reported metrics because it was not part of the defined sample.

The raw CSV includes dataset index, image name, true label (`Fake` or `Real`), generator, real-image source, architecture, resolution, individual detector scores and ensemble scores. Column names are retained in Portuguese to match the existing files.

To explore the results without repeating inference, open `notebooks/analysis_results.ipynb` using the project virtual environment and run its cells.

## Extending the pipeline

1. Implement an adapter in `src/detection/` using the `Detector` interface defined in `src/detection/base.py`.
2. Return a score between 0 and 1 from `predict(image_path)`.
3. Configure model paths in `src/config.py` and add any required upstream submodule.
4. Export the adapter in `src/detection/__init__.py` and register it in `build_detectors()` in `run.py`.
5. Update `DETECTOR_COLUMNS` in `analyze_results.py` and adapt aggregation rules and tests as needed for the new detector count.

Aggregation implementations are located in `src/aggregation/score_aggregators.py`.

## Limitations

- Evaluation uses one dataset, one sampling seed and 100 synthetic images per generator. Bootstrap confidence intervals quantify sampling uncertainty within the experiment, not generalization to other datasets.
- Scores are not calibrated; a shared threshold of 0.5 can favor some detectors over others.
- Source file formats differ between real and synthetic images, creating possible confounding effects. False positives are concentrated in FFHQ for several methods.
- Detector-specific preprocessing means external input resolutions do not necessarily equal the actual model input size.
- Resizing to square dimensions does not preserve aspect ratio. The study does not establish robustness to social-media compression or other real-world transformations.

This is a research pipeline, not a production-ready forensic tool. Its predictions should not be treated as definitive proof of image authenticity.

## References

- Park and Owens. *Community Forensics: Using Thousands of Generators to Train Fake Image Detectors*. CVPR, 2025.
- Wang et al. *CNN-Generated Images Are Surprisingly Easy to Spot... for Now*. CVPR, 2020.
- Ojha, Li and Lee. *Towards Universal Fake Image Detectors That Generalize Across Generative Models*. CVPR, 2023.
- Tan et al. *Rethinking the Up-Sampling Operations in CNN-Based Generative Network for Generalizable Deepfake Detection*. CVPR, 2024.
- Guillaro et al. *A Bias-Free Training Paradigm for More General AI-Generated Image Detection*. CVPR, 2025.
- Karageorgiou et al. *Any-Resolution AI-Generated Image Detection by Spectral Learning*. CVPR, 2025.

## Authors

Software Engineering undergraduate thesis, Inatel, 2026.

- [João Marcos Cassemiro Delfino](https://github.com/JmCassemiro)
- [Pedro Vilas Boas Vasconcelos](https://github.com/PedroVilasBoasVasconcelos)
- [Thomas Victor Dias Carvalho](https://github.com/thmsVDC)

**Supervisor:** Prof. Dr. [Marcelo Vinícius Cysneiros Aragão](https://github.com/marcelovca90).

The thesis discloses the use of OpenAI Codex to assist code implementation, review and manuscript editing. The authors retain responsibility for the implementation, experiments, analyses and conclusions.

## License

The project code is licensed under the [MIT License](LICENSE). Third-party detectors and weights retain their respective licenses. CommunityForensics-Eval is subject to its own academic, non-commercial usage terms.

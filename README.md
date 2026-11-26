# Resume Ranking using Deep Learning

Give the system a folder of resume PDFs and a job description, and it returns the candidates ranked by fit, using a fine-tuned BERT model.

This is a final-year Deep Learning project at The NorthCap University. It is based on Bhatia et al. (2019), *End-to-End Resume Parsing and Finding Candidates for a Job Description using BERT* ([arXiv:1910.03089](https://arxiv.org/abs/1910.03089)), reproduced and extended on public data.

**Authors:** Lakshy Nawani (23CSU183) and Piyush (23CSU239), B.Tech CSE (Specialization in Data Science)

## Results

| Test | TF-IDF baseline | BERT (ours) |
| --- | --- | --- |
| Pair accuracy, random negatives (paper: 72.77%) | 78.1% | **87.4%** |
| Pair accuracy, hard same-category negatives | 70.3% | **83.8%** |
| Ranking MRR | 0.592 | **0.723** |
| Ranking Hit@5 | 68.3% | **80.0%** |
| Real job postings, fit accuracy | 54.5% | **63.3%** |

These come from a fast-mode run on an RTX 3060 Ti: 3,000 training pairs per model, 2 epochs, and 60 ranking queries.

## What the project does

1. **Parses resumes.** Reads each PDF with `pdfplumber`, fixes the reading order of two-column layouts, finds sections, and splits the experience section into individual jobs. All 938 resumes were checked against their text copies: 100% of words were recovered, and the job count was exactly right for 87.0%.
2. **Builds training pairs.** Two jobs from the same person are labelled 1, and jobs from two different people are labelled 0. There are random negatives (the paper's setting) and hard negatives (two people from the same job category). The data is split 70 / 10 / 20 by candidate, so no person appears in two splits.
3. **Measures baselines.** B1 is TF-IDF cosine similarity. B2 is logistic regression on four pair features.
4. **Fine-tunes BERT.** `bert-base-uncased` is trained as a sentence-pair classifier with the full 512-token input. It fits on a 4 GB GPU using fp16 mixed precision, gradient accumulation and gradient checkpointing.
5. **Evaluates three ways:** pair accuracy, F1 and ROC-AUC; ranking with MRR, Hit@1 and Hit@5; and real job postings with real fit labels.
6. **Tunes and runs ablations.** A learning-rate sweep, plus ablations on input length, job titles, the starting point for the real-fit model, and the type of negatives.
7. **Demo.** Type any job description and get the top 10 parsed resumes.

## Project structure

```
deep learning project/
├── Resume_Ranking_Final.ipynb   # the whole project: Phase I, II and III
├── requirements.txt
├── README.md
├── archive/                     # Kaggle dataset (download separately, see below)
│   ├── Resume/Resume.csv
│   └── data/data/<CATEGORY>/<ID>.pdf
├── outputs/                     # Phase I results (created when you run)
└── outputs_phase2/              # Phase II results; Phase III in outputs_phase2/phase3/
```

## Datasets

| Dataset | Used for | Link |
| --- | --- | --- |
| Kaggle Resume Dataset (CC0) | Parsing, training pairs, baselines | [kaggle.com/datasets/snehaanbhawal/resume-dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) |
| Resume–Job Description Fit | Real fit labels (Good, Potential, No Fit) | [huggingface.co/datasets/cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) |

Download the Kaggle dataset and unzip it into a folder called `archive` next to the notebook. The notebook downloads the Hugging Face dataset and the BERT model on the first run, so you need internet access once.

## Setup (Windows)

Run these commands in a terminal opened in the project folder.

```
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

- Skip the `torch` line on a machine without an NVIDIA GPU. `requirements.txt` then installs the CPU version, and the notebook switches to DistilBERT with lighter settings.
- If `python` points to the wrong install, give the full path to the Python you want, for example `"C:\...\python.exe" -m venv venv`.
- Check that the GPU is visible:
  ```
  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
  ```
  It should print `True`.

On Linux or macOS, activate the environment with `source venv/bin/activate` and keep the other commands the same.

## How to run

1. Open `Resume_Ranking_Final.ipynb` in VS Code or Jupyter.
2. Select the `venv` kernel.
3. Click **Run All**.
4. The first cell checks the environment and repairs it if needed. If it restarts the kernel, click **Run All** again.

### Settings you can change

| Setting | Where | Default | What it does |
| --- | --- | --- | --- |
| `N_PER_CATEGORY` | Phase I, setup | `40` | Resumes sampled per job category |
| `FAST_MODE` | Phase II, settings cell | `True` | `True`: quicker run with 3,000 training pairs, 2 epochs and 60 ranking queries. `False`: full run with all pairs and 3 epochs |
| `JOB_DESCRIPTION` | Phase II, Step 9 | HR Generalist | The job description for the demo |
| `TOP_K` | Phase II, Step 9 | `10` | How many candidates the demo returns |
| `RUN_TUNING`, `RUN_ABLATION` | Phase III | `True` | Set to `False` to skip those parts |

### Estimated run time

| GPU | Fast mode | Full run |
| --- | --- | --- |
| RTX 3060 Ti (8 GB) | about 1 to 1.5 hours | about 3 to 4.5 hours |
| RTX 3050 laptop (4 GB) | about 3 to 4 hours | about 8 to 12 hours |

These are estimates. Keep the computer plugged in, and set sleep to **Never** while it runs.

## Output files

| Folder | File | Contents |
| --- | --- | --- |
| `outputs/` | `parsed_resumes.json` / `.csv` | One parsed record per resume |
| `outputs/` | `parsing_validation.csv` | Per-resume parsing check |
| `outputs/` | `pairs_{random,hard}_negatives_{train,val,test}.csv` | Training pairs |
| `outputs/` | `metrics.json` | Phase I numbers: dataset, parsing, baselines, TF-IDF ranking |
| `outputs_phase2/` | `pair_comparison.csv` | BERT vs baselines on pair classification |
| `outputs_phase2/` | `ranking_comparison.csv` | MRR, Hit@1 and Hit@5 |
| `outputs_phase2/` | `jd_fit_comparison.csv`, `jd_fit_test_predictions.csv` | Real job-posting results |
| `outputs_phase2/` | `cross_tests.csv` | Every model on every test |
| `outputs_phase2/` | `demo_top_candidates.csv` | Demo ranking |
| `outputs_phase2/` | `metrics_phase2.json` | All Phase II settings and results |
| `outputs_phase2/phase3/` | `tuning_learning_rate.csv`, `ablation.csv`, `ablation_negatives.csv`, `metrics_phase3.json` | Phase III results |

Trained models are saved in `outputs_phase2/models/`.

## Tech stack

Python 3.12 or 3.13, PyTorch, Hugging Face Transformers and Datasets, scikit-learn, pdfplumber, pandas, NumPy and Matplotlib.

## Reference

V. Bhatia, P. Rawat, A. Kumar and R. R. Shah, "End-to-End Resume Parsing and Finding Candidates for a Job Description using BERT," arXiv:1910.03089, 2019.

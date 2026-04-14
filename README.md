# AG News Transformer Classifier

Transformer-based text classification for the AG News 4-class dataset, implemented from scratch in PyTorch.

Course context: Selected Topics in AI (2025/2026)

## 1. Project Overview

Goal: classify each news sample into one of four classes.

| Label | Class |
| --- | --- |
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

The project includes:
- Data loading, cleaning, and preprocessing
- A manual tokenizer and vocabulary pipeline
- A scratch implementation of Transformer encoder components
- Controlled experiments on architecture choices
- Attention-map visualization for interpretability

## 2. Repository Structure

```
ag_news/
├── data/
│   ├── train.jsonl
│   └── test.jsonl
├── notebooks/
│   ├── AG_News.ipynb
├── requirements.txt
├── pyproject.toml
└── README.md
```

## 3. Environment Setup

Python 3.12+ is recommended.

### Option A: pip + requirements.txt

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: install from pyproject.toml

```bash
pip install -e .
```

Note: if you plan to train models, ensure PyTorch is installed for your hardware (CPU or CUDA build).

## 4. How to Run the Notebook

### Recommended (VS Code)

1. Open this folder in VS Code.
2. Select the Python interpreter from the created `.venv`.
3. Open `notebooks/AG_News.ipynb`.
4. Run cells top-to-bottom.

### CLI (Jupyter)

```bash
jupyter lab
```

Then open `notebooks/AG_News.ipynb` and execute all cells.

### Optional: Run the percent-script version

If you prefer script-like notebook cells, use `notebooks/# %% [markdown].py` in VS Code and execute each cell block.

### Data Source Note

The current notebook loads AG News from Hugging Face JSONL URLs. If offline/local execution is needed, switch those paths to:
- `data/train.jsonl`
- `data/test.jsonl`

## 5. Design Choices (And Why)

### 5.1 Why a Transformer?

Transformer self-attention models token-token interactions directly, making it effective for text classification while enabling parallel computation across sequence positions. Even for short texts, attention can capture informative token context better than plain bag-of-words methods.

### 5.2 Why this preprocessing/tokenization?

- Lowercasing and regex cleaning reduce sparsity and vocabulary noise.
- Joining title + description enriches the semantic signal per sample.
- A fixed max length (80) keeps sequence shapes consistent and compute manageable.
- A train-split-only vocabulary prevents data leakage.

### 5.3 Why these hyperparameters?

Base configuration used in the notebook:

| Hyperparameter | Value | Rationale |
| --- | --- | --- |
| `d_model` | 128 | Enough capacity for AG News without over-expensive training |
| `num_heads` | 4 (baseline) | Standard multi-view attention factorization |
| `d_ff` | 512 | Common 4x expansion relative to model width |
| `num_blocks` | 2 | Good depth/cost balance for this dataset |
| `max_len` | 80 | Covers nearly all preprocessed samples |
| `dropout` | 0.1 | Mild regularization against overfitting |
| `lr` | 1e-4 | Stable optimization for scratch Transformer |
| `epochs` | 15 | Upper limit with early stopping |
| `patience` | 5 | Stop when validation no longer improves |
| `clip_norm` | 1.0 | Gradient stabilization |

These settings intentionally prioritize stability, interpretability, and reproducibility over aggressive model scaling.

## 6. Experimental Analysis: Justifying the Results

### 6.1 Experiment A: Number of Attention Heads (1 vs. 4)

Result:
- The 4-head setup did not produce a meaningful improvement over 1 head.
- Convergence rates and final validation/test metrics were highly similar.
- Loss curves were nearly overlapping.

Analysis:
- Multi-head attention is most beneficial when tasks require learning multiple distinct relationships simultaneously (for example, rich syntax/semantics in generation or translation).
- AG News is a short-text topic classification task where strong class keywords often dominate decisions.
- In this setting, one head with `d_model = 128` appears sufficiently expressive to capture core keyword-label mappings.
- Adding more heads increased architectural complexity without adding substantial new information, suggesting performance was close to the task ceiling for this model scale.

Interpretation:
- For simple topic classification, one sufficiently strong attention head can be highly efficient.
- More heads do not automatically imply better accuracy.

### 6.2 Experiment B: Positional Encoding Impact

Result:
- Removing positional encoding did not hurt performance.
- `with_pe` and `without_pe` variants achieved nearly identical accuracy and similarly stable convergence.

Analysis:
- Positional encoding is essential when order and syntax strongly affect meaning.
- AG News labels are often inferable from topic-specific vocabulary presence (for example: "championship", "stocks", "software") rather than strict token order.
- Without positional encoding, the model behaves like a contextualized, attention-based keyword aggregator.
- For this dataset, explicit order information added little predictive benefit and mainly increased representational complexity.

Interpretation:
- In keyword-driven short-text classification, order-awareness can have limited marginal value.
- The experiment supports the claim that this task is more lexical-signal dominant than sequence-structure dominant.

## 7. Advantages and Limitations of Self-Attention for This Task

Advantages:
- Captures global token interactions directly.
- Fully parallelizable across sequence positions.
- Provides interpretable attention maps for qualitative analysis.
- Flexible architecture that scales to harder NLP tasks.

Limitations:
- Quadratic attention cost in sequence length, $O(T^2)$.
- Can be over-parameterized for short, keyword-driven tasks.
- Performance gains from architectural complexity may saturate quickly on simpler datasets.
- Attention weights are useful signals but not a complete causal explanation.

## 8. Challenges Faced and How They Were Overcome

1. Vocabulary explosion and token sparsity
- Solution: aggressive text normalization and building vocabulary from train split only.

2. Training instability (occasional noisy gradients)
- Solution: manual gradient clipping (`clip_norm = 1.0`) plus controlled learning rate.

3. Padding interference in attention
- Solution: explicit padding mask in self-attention score computation.

4. Reproducibility across runs
- Solution: fixed random seeds for Python, NumPy, and PyTorch; deterministic backend settings.

5. Fair experimental comparison
- Solution: keep a shared baseline and alter only one factor per experiment (heads or positional encoding).

## 9. Reproducibility Checklist

- Use the same random seed (`SEED = 42`)
- Keep the same split policy (70/15/15 after shuffle)
- Keep preprocessing steps unchanged
- Run experiments with identical base config except the tested variable
- Compare both loss curves and final metrics (accuracy + macro F1)

## 10. Suggested Report Figures

- Train/validation loss curves for Experiment A (1 vs. 4 heads)
- Train/validation loss curves for Experiment B (with vs. without positional encoding)
- Validation accuracy comparison figure for each experiment
- Optional attention heatmaps for one sample per class

## 11. Conclusion

The experiments show that AG News classification is largely driven by strong lexical topic cues. A compact Transformer already reaches high performance, while increasing head count or adding positional encoding yields limited benefit in this specific setting. This is a useful practical lesson: model complexity should be matched to task complexity, and ablations are essential to justify architectural choices.


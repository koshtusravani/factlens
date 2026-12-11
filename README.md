# FactLens

Evidence-grounded claim verification on FEVER. FactLens retrieves Wikipedia evidence with a
two-stage retriever (exact title match plus BM25 over SQLite FTS5, then lexical, dense, or hybrid
sentence ranking) and classifies each claim as SUPPORTED, REFUTED, or NOT ENOUGH INFO with a
fine-tuned DeBERTa-v3-small. A Streamlit app shows the verdict, class probabilities, evidence with
sources, and an extractive explanation.

**Team:** Trisha (retrieval and data), Sravani (models, evaluation, integration)

**Research question:** How much does retrieved evidence improve the accuracy and explainability
of fine-tuned transformers for claim verification, beyond what claim wording alone allows?

## Quick start

    python -m venv .venv
    .venv\Scripts\activate              (macOS: source .venv/bin/activate)
    pip install -r requirements.txt
    pip install -e .
    pytest

## Pipeline

| Step | Script                  | Owner   | Output                                         |
| ---- | ----------------------- | ------- | ---------------------------------------------- |
| 0    | 00_download_data.py     | Trisha  | data/fever, data/wiki-pages                    |
| 1    | 01_make_splits.py       | Sravani | splits/val_ids.txt (committed)                 |
| 2    | 02_build_wiki_db.py     | Trisha  | indexes/wiki.db                                |
| 3    | 03_run_retrieval.py     | Trisha  | Retrieved pairs and retrieval metrics          |
| 4    | 04_build_gold_pairs.py  | Sravani | Gold pairs with sampled NEI evidence           |
| 5    | 05_train_baselines.py   | Sravani | TF-IDF and Logistic Regression results         |
| 6    | 06_train_transformer.py | Sravani | DeBERTa checkpoints (Kaggle or Colab GPU)      |
| 7    | 07_evaluate.py          | Sravani | Accuracy, macro F1, FEVER score, error buckets |
| 8    | 08_faiss_retrieval.py   | Trisha  | Dense-only FAISS comparison                    |
| 9    | 09_eval_symmetric.py    | Sravani | Symmetric FEVER robustness                     |
| 10   | 10_results_table.py     | Shared  | outputs/results.md                             |
| 11   | 11_sample_errors.py     | Sravani | Model error sample for manual analysis         |
| 12   | 12_retrieval_errors.py  | Trisha  | Retrieval miss groups and sample               |
| 13   | 13_plot_confusion.py    | Trisha  | docs/figures/confusion_e7.png                  |

Demo and app (download the E7 model once; both then run fully offline on CPU):

    hf download sravanikoshtu/factlens-e7 --local-dir checkpoints/factlens-e7
    python demo.py                       (three example claims in the terminal)
    python demo.py "Your claim here."    (any claim; add --interactive to type several)
    streamlit run app/streamlit_app.py   (web interface)

## Design decisions

- **Splits.** Official FEVER test labels are hidden, so the labeled shared-task dev set is the
  test set, and 5% of train (stratified, seed 42) is validation. Only claim IDs are committed.
- **NEI evidence.** NOT ENOUGH INFO claims have no gold evidence, so training pairs use the
  retriever's top sentences as hard negatives. A random-sentence variant is kept as an ablation.
- **Scale.** The dump has about 5.4M pages and 25M sentences. A flat FAISS index over all of it
  would need tens of GB, so retrieval runs in two stages: documents first, then sentences inside
  them. FAISS is used on a reproducible subcorpus for the dense-only comparison.
- **Title prefixes.** Every evidence sentence is passed to the model as "Title: sentence", so
  pronouns have a referent.
- **FEVER score.** Matches the official scorer: a correct label counts only when a complete gold
  evidence set appears within the first five predicted sentences.
- **Artifacts.** Claim-only models and Symmetric FEVER measure how much performance comes from
  claim wording rather than evidence.
- **Naming.** A classifier produces the verdict, so the system is described as
  retrieval-augmented verification. Explanations are extractive and quote retrieved text only.

## Results

All numbers are on the test split (19,998 claims) unless marked val. The full tables and
findings are in [docs/experiments.md](docs/experiments.md).

Retrieval (recall of the gold evidence in the top 5):

| Setup                                      | doc R@5     | sent R@5    |
| ------------------------------------------ | ----------- | ----------- |
| BM25 only, no title match (R0)             | 0.496 (val) | 0.429 (val) |
| Title match plus BM25 (R1)                 | 0.818       | 0.677       |
| Title match plus hybrid ranking (R3, used) | 0.818       | 0.748       |
| FAISS dense-only on a subcorpus (R4)       | 0.893 (val) | 0.758 (val) |

Verification:

| Model                                                  | Evidence at test time | Acc   | Macro F1 | FEVER |
| ------------------------------------------------------ | --------------------- | ----- | -------- | ----- |
| TF-IDF + LR, claim only (E1)                           | None                  | 0.547 | 0.548    | n/a   |
| DeBERTa-v3-small, claim only (E4)                      | None                  | 0.632 | 0.624    | n/a   |
| DeBERTa-v3-small, trained on gold (E6)                 | Retrieved             | 0.426 | 0.371    | 0.414 |
| DeBERTa-v3-small, gold plus retrieved (E7, in the app) | Retrieved             | 0.753 | 0.749    | 0.634 |
| Same, starting from MNLI (E8)                          | Retrieved             | 0.755 | 0.750    | 0.634 |
| E7 with gold evidence (oracle)                         | Gold                  | 0.871 | 0.870    | 0.870 |

Confusion matrix for E7 on retrieved test evidence:

![E7 confusion matrix](docs/figures/confusion_e7.png)

Most mistakes involve NOT ENOUGH INFO. A quarter of NEI claims are called SUPPORTED, often
because the retrieved sentences are on topic, and 17% of REFUTES claims come out as NEI when
the refuting sentence wasn't retrieved.

What we found:

- Claim wording alone gets 0.63, well above chance (0.33), so FEVER claims leak a lot. On
  Symmetric FEVER the claim-only model drops to exactly 0.50, while E7 keeps 0.84.
- Training only on gold evidence breaks on retrieved evidence (E6). Mixing in retrieved
  evidence during training (E7) fixes it.
- Starting from an NLI model (E8) didn't help at our data size.
- Retrieval is the main limit. With sent R@5 at 0.748 the best possible FEVER score is about
  0.83, and E7 gets 0.634. See [docs/retrieval_errors.md](docs/retrieval_errors.md) for
  where retrieval fails.

## Limitations

The knowledge base is the June 2017 Wikipedia snapshot, so newer facts are out of scope. Live web
retrieval is future work.

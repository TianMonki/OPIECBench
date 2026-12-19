# Rethinking Open Knowledge Base Canonicalization under Coexisting Synonymy and Homonymy

This repository contains benchmark construction code and the main experiments for a two-stage canonicalization framework on OPIEC-Homo and OPIEC-Syno:

1. Homonymy resolution using contextual BERT, HAC, and entity-linking supervision.
2. Synonymy consolidation using semantic and TransE-based factual views.

## Repository structure

```text
.
├── code_main/
├── code_dataset/
├── data/
├── init_dict/
├── plm/
└── requirements.txt
```

`code_main/` includes preprocessing, both training stages, and evaluation. `code_dataset/` contains the benchmark construction pipeline.
Generated caches, checkpoints, and results are written to `file/` and `output/` and excluded from version control.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
```

## Data and pretrained models

Place the final benchmarks and entity-linking evidence under `data/` as described in [data/README.md](data/README.md).
The dataset identifiers used by the code are `name_ambi` for OPIEC-Homo and `ent_multi` for OPIEC-Syno.

- [OPIEC-Homo triples](https://drive.google.com/file/d/1eOmLIsjVvkAK3tJUXOlQIf8IQDHY0cCA/view?usp=drive_link)
- [OPIEC-Syno triples](https://drive.google.com/file/d/11BDs5YT19q32nEFIPKtUbKtRVRQ-SwW-/view?usp=drive_link)

Place the word vectors as described in [init_dict/README.md](init_dict/README.md), and the pretrained BERT model and tokenizer as described in [plm/README.md](plm/README.md).
Datasets, entity-linking evidence, word vectors, and model weights must be supplied separately.

## Benchmark construction

Prepare the OPIEC-Linked AVRO corpus and the entity-linking files:

```text
OPIEC-master/avroschema/TripleLinked.avsc
OPIEC-Linked/OPIEC-Linked-triples/part-r-*.avro
OPIEC-Linked/OPIEC-Linked-triples-Final/part-r-*.avro
ent_link_desc/ent_link_dict
ent_link_desc/ent_link_des
```

Run the construction pipeline from `code_dataset/`:

```bash
cd code_dataset
python 1_first_filtration.py
python 2_filtration_redirect_rm.py
python 3_name_ambi.py
python 4_final_dataset.py name_ambi
python 3_ent_multi.py
python 4_final_dataset.py ent_multi
```

Intermediate files are written to `file/`; final datasets are written to `data/`.

## Running the main experiments

The current implementation uses CUDA for TransE and selects `cuda:1` for BERT, so it expects a CUDA environment with GPU index 1 available.

Run experiments from `code_main/`:

```bash
cd code_main
python main.py -data name_ambi -reset
python main.py -data ent_multi -reset
```

The default HAC distance threshold is `0.5`, and the high-confidence filtering ratio is `0.1`.

In Stage 2, `ARI` compares the triple cluster assignments before and after a merge round. The neighbor-count increment is:

```text
delta_k = 3                              if ARI >= 0.999
delta_k = floor(-log10(1 - ARI))          otherwise
```

The calculation uses the unrounded ARI without subtracting an offset.

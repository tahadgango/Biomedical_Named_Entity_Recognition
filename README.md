# 🏥 BioBERT Medical Named Entity Recognition

Fine-tuning **BioBERT** (`dmis-lab/biobert-base-cased-v1.1`) for **Named Entity Recognition (NER)** on biomedical case reports.

The project uses a Transformer-based language model pretrained on biomedical literature to identify and classify medical entities in free-form clinical text.

The model recognizes:
- Diseases and symptoms
- Signs and clinical findings
- Medications and dosages
- Diagnostic procedures
- Laboratory values
- Other biomedical entities

Built with **PyTorch** and Hugging Face Transformers, with support for Apple Silicon GPU acceleration through Metal Performance Shaders (MPS).

## Dataset

**[MACCROBAT2018](https://figshare.com/articles/dataset/MACCROBAT2018/9764942)**

A collection of approximately 200 annotated biomedical case reports.

The original dataset contains `.txt` files and corresponding `.ann` annotation files. These annotations are converted into BIO tagging format for token-level classification.

- Approximately 40 entity types.
- 78 BIO labels + `O`.
- Training, validation, and test splits.

## Model Architecture

BioBERT is a BERT-based language model pretrained on biomedical text.

For this task, a token classification layer is added on top of the pretrained encoder to predict an entity label for each input token.

**Architecture:**

`Input Text → BioBERT → Token Classification Layer → BIO Labels`

The model is fine-tuned using supervised learning on the annotated medical dataset.

## Project Structure

```text
biobert-medical-ner/
│
├── data/
│   ├── MACCROBAT/              # Raw dataset
│   ├── bio_data_files/         # BIO-formatted data
│   ├── train/val/test.npz      # Tokenized datasets
│   ├── label2id.json
│   └── id2label.json
│
├── notebooks/
│   ├── 00_data_download.ipynb
│   ├── 01_eda_and_json_export.ipynb
│   ├── 02_convert_to_bio.ipynb
│   ├── 03_preprocessing.ipynb
│   └── 04_train_biobert.ipynb
│
├── src/
│   ├── config.py
│   ├── device.py
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   └── biobert_ner/
│
├── environment.yml
├── requirements.txt
└── README.md
```

## Setup

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate biobert-ner
```

Alternatively, install dependencies using pip:

```bash
pip install -r requirements.txt
```

Download the spaCy English model (required for notebooks 01–02):

```bash
python -m spacy download en_core_web_sm
```

### Device Configuration

The project automatically selects the available computation device:

- Apple Silicon: MPS (Metal)
- NVIDIA GPU: CUDA
- Otherwise: CPU

Check the selected device:

```bash
python src/device.py
```

## Training

The repository includes preprocessed training tensors, so you can start fine-tuning directly without repeating the preprocessing steps.

```bash
python src/train.py
```

The fine-tuned model is saved to:

```text
models/biobert_ner/
```

## Evaluation

Evaluate the model on the test set:

```bash
python src/evaluate.py
```

The evaluation uses entity-level metrics:

- Precision
- Recall
- F1-score

Padding tokens and the `O` label are excluded from entity-level evaluation.

## Inference

Run the trained model on new medical text:

```bash
python src/predict.py "The patient complained of fatigue and severe chest pain."
```

The model predicts the corresponding biomedical entities and their labels.

## Reproducing the Project

To reproduce the complete pipeline from the original dataset, run the notebooks in the following order:

1. **Data Download:** Download MACCROBAT2018.
2. **Exploratory Data Analysis:** Explore annotations and export the dataset into JSON.
3. **BIO Conversion:** Convert annotations into BIO tagging format.
4. **Preprocessing:** Tokenize the data and generate model inputs.
5. **Model Training:** Fine-tune BioBERT and evaluate its performance.

## Purpose

The objective of this project is to explore **Biomedical NLP** and apply Transformer-based models to medical information extraction.

It also provides an opportunity to study token classification, transfer learning, subword tokenization, and fine-tuning pretrained language models on domain-specific datasets.

**Technologies:** Python, PyTorch, BioBERT, Hugging Face Transformers, NumPy, spaCy.
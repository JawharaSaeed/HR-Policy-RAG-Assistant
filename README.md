# HR Policy Q&A Assistant

A **Hybrid Extractive Retrieval-Augmented Generation (RAG)** portfolio project that allows users to upload an HR policy PDF, ask questions about its content, and receive answers extracted directly from relevant policy passages.

The application combines semantic search and keyword matching to retrieve relevant information, then selects supporting sentences from the original document instead of generating answers with a language model.

> **Project Status:** Working portfolio prototype. This project uses fictional HR policies for technical demonstration and evaluation purposes. It is not intended for real HR, legal, or employment decisions.

## Key Features

- **PDF Upload:** Upload an HR policy document through a Streamlit interface.
- **Text Extraction:** Extract text and page information using PyPDF.
- **Semantic Search:** Generate embeddings using `all-MiniLM-L6-v2`.
- **Hybrid Retrieval:** Combine semantic similarity and keyword matching to retrieve relevant passages.
- **Extractive Answering:** Select relevant sentences directly from retrieved source text.
- **Source References:** Display supporting passages and their document page numbers.
- **Conservative Abstention:** Avoid unsupported answers when sufficient evidence cannot be found.

## Screenshots

### Application Interface

![HR Policy Q&A Assistant](screenshots/app-demo.png)

### Evaluation Results

![Evaluation Results](screenshots/evaluation-results.png)

## How It Works

1. Upload an HR policy PDF.
2. Extract text and split it into policy-specific passages.
3. Generate semantic embeddings using Sentence Transformers.
4. Store and retrieve passages using ChromaDB.
5. Combine semantic retrieval and keyword matching to rank relevant passages.
6. Select the most relevant supporting sentences from the retrieved text.
7. Display the answer with its supporting source passages and page numbers.
8. Abstain when sufficient supporting evidence is unavailable.

## Technologies

- Python
- Streamlit
- Sentence Transformers — `all-MiniLM-L6-v2`
- ChromaDB
- PyPDF

## Evaluation

The project includes a custom evaluation dataset and an evaluation script to assess retrieval performance, answer correctness, and abstention behavior.

**Latest Evaluation Results:**

| Metric | Result |
|---|---:|
| Retrieval Hit Rate@3 | 100% (21/21) |
| Answer Accuracy | 100% (21/21) |
| Abstention Accuracy | 75% (3/4) |
| Overall Passed Tests | 24/25 (96%) |

The evaluation dataset contains 25 questions:

- 21 questions with answers supported by the sample policy.
- 4 questions designed to test whether the system abstains when information is unavailable or insufficient.

### Evaluation Methodology

- **Retrieval Hit Rate@3:** Checks whether the retrieved passages contain all expected fact groups within the top three results.
- **Answer Accuracy:** Checks whether the extracted answer contains the expected facts defined in the evaluation dataset.
- **Abstention Accuracy:** Checks whether the system correctly abstains when the expected information is unavailable.
- **Overall Passed Tests:** Measures the number of tests that satisfy their evaluation criteria.

The evaluation uses predefined expected facts and text matching. It does not represent a comprehensive semantic evaluation of answer quality.

### Observed Failure Case

**Test ID: Q21**

Question: How many days in advance must annual leave be requested?

Expected behavior: The system should explicitly state that the policy does not specify an exact number of days.

Actual behavior: The system retrieved a relevant passage stating that annual leave should be requested in advance, but did not explicitly clarify that the exact timeframe was unspecified.

This case highlights a limitation in handling partially available information, where a retrieved passage is relevant but does not fully answer the question.

### Running the Evaluation

```bash
python evaluate.py
```

The detailed evaluation report is saved locally as `evaluation_results.csv`.

*These results reflect performance on a small, custom test dataset using fictional HR policies. They should not be interpreted as a measure of general performance across different HR documents.*

## Repository Structure

```text
HR-Policy-RAG-Assistant/
│
├── app.py
├── evaluate.py
├── evaluation_dataset.json
├── requirements.txt
├── README.md
├── .gitignore
│
├── screenshots/
│   ├── app-demo.png
│   └── evaluation-results.png
│
├── sample_documents/
│   ├── sample_company_hr_policies.pdf
│   └── company_policy.txt
│
└── src/
    └── rag_engine.py
```

Local virtual environments, ChromaDB data, and generated evaluation reports are excluded from version control.

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Internet connection for downloading the embedding model on the first run

### 1. Clone the repository

```bash
git clone https://github.com/JawharaSaeed/HR-Policy-RAG-Assistant.git
cd HR-Policy-RAG-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```powershell
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

Upload `sample_documents/sample_company_hr_policies.pdf` to try the application.

The first run downloads the pretrained embedding model and may take a few minutes.

## Example Questions

- How many annual leave days do employees receive after one year?
- When must carried-over annual leave be used?
- What are the standard working hours?
- How many days per week can eligible employees work remotely?
- How long is the probation period?
- Does the policy specify dental insurance coverage?

## Limitations and Responsible Use

- This is an educational portfolio prototype, not a production HR system.
- The included sample policies are fictional and intended for technical practice.
- Answers are extracted from retrieved passages and may not cover every relevant detail.
- The system may return partially relevant information when a question asks for details not explicitly specified in the document.
- Retrieval thresholds may require tuning for different document collections.
- The application currently processes one uploaded PDF at a time.
- The evaluation results are based on a small custom dataset and do not establish production-level reliability.
- Always verify the displayed source passages before relying on an answer.

## Future Improvements

- Expand evaluation coverage with more diverse questions and policy documents.
- Improve handling of partially available information and negatively phrased questions.
- Support multiple document uploads and document collections.
- Enhance source highlighting and answer traceability.

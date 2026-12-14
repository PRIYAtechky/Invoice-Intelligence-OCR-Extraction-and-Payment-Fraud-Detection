
# Invoice Intelligence – OCR Extraction and Payment Fraud Detection

An intelligent invoice processing system that automates invoice data extraction, validation, and payment fraud detection using multi-engine OCR, rule-based processing, and machine learning.

<img src="https://i.pinimg.com/originals/fc/71/63/fc71635c7f1b09ed30413f59bb749582.gif](https://cdn.dribbble.com/userupload/23163669/file/original-33613fcd16243932816ae19cd4d8501d.gif" width="60%" height="10%">

## Project Overview

Invoice Intelligence is designed to simplify accounts payable operations by automating the processing of scanned and digital invoices.

The system extracts financial information from invoice documents, validates the extracted data against predefined business rules, and identifies suspicious transactions using fraud detection techniques.

It also provides a Streamlit-based review dashboard and a FastAPI service for invoice processing and monitoring.

## System Workflow

1. Invoice Upload
2. Image Preprocessing
3. Multi-Engine OCR
4. Hybrid Data Extraction
5. Invoice Validation
6. Fraud Detection
7. Database Storage
8. Invoice Review Dashboard

## Key Features

### 1 Invoice Upload and Preprocessing

- Supports JPG, PNG, and PDF invoice formats.
- Supports multi-page invoice processing.
- Supports batch invoice ingestion.
- Includes manual invoice entry.
- Performs image enhancement before OCR processing.
- Applies deskewing, denoising, CLAHE, orientation detection, and Otsu thresholding.

### 2 Multi-Engine OCR

The system uses two OCR engines:

- PaddleOCR through RapidOCR ONNX.
- EasyOCR.

OCR engines are used to recognize text from invoice images. Their performance can be evaluated using Character Error Rate (CER) and processing latency.

### 3 Hybrid Data Extraction

The extraction engine combines deterministic rule-based processing and Google Gemini AI.

- Regular expressions extract structured fields such as invoice numbers, dates, GSTIN, currency values, and purchase order references.
- Google Gemini AI assists with extracting structured information from invoice text.
- Extracted information is organized into JSON format.
- Field-level confidence and extraction provenance are maintained.
- Offline rule-based extraction is available when Gemini is not configured.

### 4 Invoice Validation

The system implements nine validation checks:

1. Mandatory Field Completeness
2. Arithmetic and Total Reconciliation
3. GSTIN Structure and State Code Validation
4. Vendor Master Verification
5. Three-Way Purchase Order Matching
6. Remittance Bank Account Verification
7. HSN Item Catalog Compliance
8. Financial Approval Limit Validation
9. Duplicate Invoice Detection

These checks help identify missing information, incorrect calculations, vendor mismatches, and duplicate invoices.

### 5 Payment Fraud Detection

The fraud detection engine identifies suspicious invoice and payment patterns using predefined rules and machine learning.

Detection capabilities include:

- Exact Duplicate Billing
- Bank Account Diversion
- Approval Limit Circumvention
- Purchase Order Budget Overruns
- Vendor Mismatches and Blacklisted Vendor Invoicing
- Fuzzy or Near-Duplicate Billing
- Price and Tax Anomaly Detection using Isolation Forest

The system also calculates a Vendor Risk Index ranging from 0 to 100.

### 6 Review Dashboard and Audit Trail

The Streamlit dashboard provides:

- Invoice document and extracted data review.
- Invoice line-item inspection.
- Validation results and fraud alerts.
- Manual correction of extracted fields.
- Invoice approval and rejection.
- Fraud escalation.
- Chronological audit logging of changes and reviewer decisions.

Critical fraud alerts prevent automatic invoice approval.

## 💻Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Backend API | FastAPI |
| OCR | PaddleOCR (RapidOCR ONNX), EasyOCR |
| Image Processing | OpenCV |
| AI-Based Extraction | Google Gemini API |
| Data Extraction | Regular Expressions |
| Machine Learning | Isolation Forest |
| Database | SQLite |
| ORM | SQLAlchemy |
| Testing | Pytest |


## 📁Project Structure

```text
Invoice-Intelligence-OCR-Extraction-and-Payment-Fraud-Detection/
│
├── .streamlit/
├── config/
├── data/
│   ├── reference/
│   ├── initial/
│   ├── incoming_batches/
│   └── processed/
│
├── docs/
├── src/
│   ├── preprocessing/
│   ├── ocr/
│   ├── extraction/
│   ├── validation/
│   ├── fraud/
│   ├── database/
│   ├── pipeline/
│   └── api/
│
├── tests/
├── app.py
├── requirements.txt
├── run_local.bat
├── run_local.sh
└── README.md
```

## 📥Installation and Execution

### Prerequisites

- Python 3.10 or 3.11
- Git

### Clone the Repository

```bash
git clone https://github.com/PRIYAtechky/Invoice-Intelligence-OCR-Extraction-and-Payment-Fraud-Detection.git

cd Invoice-Intelligence-OCR-Extraction-and-Payment-Fraud-Detection
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

For Windows:

```bash
run_local.bat
```

For Linux / macOS:

```bash
chmod +x run_local.sh
./run_local.sh
```

Alternatively:

```bash
streamlit run app.py
```

The Streamlit application runs at:

http://localhost:8501

### Run the FastAPI Service

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

API documentation:

http://localhost:8000/docs

## Running Tests

```bash
pytest tests/ -v
```

The repository documents a test suite of 28 automated tests covering preprocessing, OCR, extraction, validation, fraud detection, database persistence, and API functionality.

## Gemini API Configuration

The application supports Google Gemini API configuration through its Settings page.

- Enter the Google Gemini API key.
- Save and validate the key.
- The key is stored in the local environment configuration.
- When Gemini is unavailable, the system can use local OCR and deterministic rule-based extraction.


Invoice Intelligence combines OCR, AI-based extraction, financial validation, and machine learning-based fraud detection to automate invoice processing.

The system helps reduce manual effort, improve data accuracy, identify suspicious transactions, and support reliable invoice review and approval.

## License

This project is licensed under the MIT License.

---
name: pdf-helper
description: Extract and analyze text from PDF documents
license: MIT
allowed-tools:
  - bash
  - file_read
---

# PDF Helper Skill

This skill helps you work with PDF documents.

## Capabilities

- Extract text from PDFs
- Summarize PDF content
- Search within PDFs

## Usage

1. User provides a PDF file path
2. Use `pdftotext` or Python libraries to extract content
3. Process and return results

## Example Commands

```bash
# Using Python
python -c "import PyPDF2; ..."
```
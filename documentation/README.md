# Capstone Report Tools

This repository contains tools for analyzing academic capstone reports and generating new report templates based on the analysis.

## Contents

- `extract_pdf_text.py`: Extracts text from PDF files
- `extract_report_sections.py`: Analyzes extracted text to identify key report sections
- `generate_capstone_report.py`: Creates new report templates with customizable fields
- `capstone_report_template.md`: A comprehensive template for capstone reports

## How to Use

### 1. Extract Text from PDFs

Place your PDF reports in a directory (e.g., `report_examples`) and run:

```bash
python extract_pdf_text.py
```

This will create an `extracted_text` directory containing text files for each PDF.

### 2. Extract Report Sections

After extracting text from PDFs, run:

```bash
python extract_report_sections.py
```

This will:
- Analyze each text file to identify key sections (title, abstract, table of contents, etc.)
- Create individual templates for each report in the `report_template` directory
- Generate a combined `capstone_report_structure.md` with examples from all reports

### 3. Generate a New Report

To create a new report based on the template, run:

```bash
python generate_capstone_report.py --interactive
```

This will prompt you for project details and generate a new report file.

Alternatively, you can specify details directly:

```bash
python generate_capstone_report.py --title "Your Project Title" --author "Your Name" --year "2024/2025" --supervisors "Supervisor Name" --organization "Company Name"
```

## Command-line Options

### generate_capstone_report.py

```
--template      Path to template file (default: capstone_report_template.md)
--output        Output file path (default: based on project title)
--interactive   Use interactive mode to input project details
--title         Project title
--author        Author name
--year          Academic year
--supervisors   Supervisor names (comma separated)
--organization  Collaborating organization/company
```

## Report Template Structure

The generated template includes sections for:

- Title Page
- Dedication
- Acknowledgments
- Abstract
- Table of Contents
- Introduction
- Project Context
- Literature Review
- Methodology
- Implementation
- Results and Evaluation
- Conclusion
- References
- Appendices

## Customization

You can modify the `capstone_report_template.md` file to customize the structure and content of generated reports.
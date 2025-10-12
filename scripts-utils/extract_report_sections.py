import os
import re

def extract_sections(text_file_path):
    """Extract key sections from a report text file"""
    with open(text_file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    
    # Extract report name from file path
    report_name = os.path.basename(text_file_path).replace('.txt', '')
    
    # Dictionary to store extracted sections
    sections = {
        'report_name': report_name,
        'title': '',
        'author': '',
        'abstract': '',
        'table_of_contents': '',
        'introduction': '',
        'methodology': '',
        'conclusion': '',
        'references': ''
    }
    
    # Extract title (usually in the first few pages)
    title_match = re.search(r'--- Page 1 ---\n(.+?)\n--- Page', content, re.DOTALL)
    if title_match and title_match.group(1):
        sections['title'] = title_match.group(1).strip()
    
    # Extract author (usually mentioned with "Elaboré Par" or "Prepared by")
    author_match = re.search(r'(Elaboré Par|Prepared by)\s*\n([^\n]+)', content)
    if author_match and author_match.group(2):
        sections['author'] = author_match.group(2).strip()
    
    # Extract abstract (usually after "Résumé" or "Abstract")
    abstract_match = re.search(r'(Résumé|Abstract)\s*\n(.+?)\n--- Page', content, re.DOTALL)
    if abstract_match and abstract_match.group(2):
        sections['abstract'] = abstract_match.group(2).strip()
    
    # Extract table of contents
    toc_match = re.search(r'TABLE DES MATIÈRES|SOMMAIRE|Table of Contents|Contents\s*\n(.+?)\n--- Page', content, re.DOTALL)
    if toc_match and toc_match.group(1):
        sections['table_of_contents'] = toc_match.group(1).strip()
    
    # Extract introduction
    intro_match = re.search(r'INTRODUCTION GÉNÉRALE|Introduction\s*\n(.+?)\n--- Page', content, re.DOTALL)
    if intro_match and intro_match.group(1):
        sections['introduction'] = intro_match.group(1).strip()
    
    # Extract methodology (look for methodology-related terms)
    method_match = re.search(r'Méthodologie|Methodology|Approche|Approach\s*\n(.+?)\n--- Page', content, re.DOTALL)
    if method_match and method_match.group(1):
        sections['methodology'] = method_match.group(1).strip()
    
    # Extract conclusion
    conclusion_match = re.search(r'CONCLUSION|Conclusion\s*\n(.+?)\n--- Page', content, re.DOTALL)
    if conclusion_match and conclusion_match.group(1):
        sections['conclusion'] = conclusion_match.group(1).strip()
    
    # Extract references
    references_match = re.search(r'RÉFÉRENCES|References|BIBLIOGRAPHIE|Bibliography\s*\n(.+?)\n--- Page', content, re.DOTALL)
    if references_match and references_match.group(1):
        sections['references'] = references_match.group(1).strip()
    
    return sections

def create_report_structure(sections_list, output_file):
    """Create a structured report template based on extracted sections"""
    structure = "# Capstone Report Structure Template\n\n"
    
    # Title Page
    structure += "## Title Page\n\n"
    structure += "- **Title**: [Your Project Title]\n"
    structure += "- **Author**: [Your Name]\n"
    structure += "- **Academic Year**: [Current Academic Year]\n"
    structure += "- **Supervisors**: [Supervisor Names]\n\n"
    
    # Abstract
    structure += "## Abstract\n\n"
    structure += "[Brief summary of your project, objectives, methods, and key results]\n\n"
    
    # Table of Contents
    structure += "## Table of Contents\n\n"
    structure += "[Will be generated automatically]\n\n"
    
    # Introduction
    structure += "## Introduction\n\n"
    structure += "[Introduce your project, its context, motivation, and objectives]\n\n"
    
    # Background/Literature Review
    structure += "## Background and Literature Review\n\n"
    structure += "[Review of relevant literature and technologies]\n\n"
    
    # Methodology
    structure += "## Methodology\n\n"
    structure += "[Describe your approach, methods, and tools used]\n\n"
    
    # Implementation
    structure += "## Implementation\n\n"
    structure += "### System Architecture\n\n"
    structure += "[Describe the overall architecture of your system]\n\n"
    structure += "### Enhanced Prompt System\n\n"
    structure += "[Details about the enhanced prompt system implementation]\n\n"
    structure += "### Local LLM Integration\n\n"
    structure += "[Details about local LLM integration]\n\n"
    structure += "### NLU Components\n\n"
    structure += "[Details about NLU components]\n\n"
    
    # Results and Evaluation
    structure += "## Results and Evaluation\n\n"
    structure += "[Present your results and evaluation metrics]\n\n"
    
    # Discussion
    structure += "## Discussion\n\n"
    structure += "[Discuss your findings, limitations, and implications]\n\n"
    
    # Future Work
    structure += "## Future Work\n\n"
    structure += "[Describe potential future improvements and extensions]\n\n"
    
    # Conclusion
    structure += "## Conclusion\n\n"
    structure += "[Summarize your project and its contributions]\n\n"
    
    # References
    structure += "## References\n\n"
    structure += "[List of references cited in your report]\n\n"
    
    # Appendices
    structure += "## Appendices\n\n"
    structure += "[Additional materials, code snippets, etc.]\n\n"
    
    # Example sections from analyzed reports
    structure += "## Example Sections from Analyzed Reports\n\n"
    
    for i, sections in enumerate(sections_list):
        structure += f"### Example {i+1}: {sections['report_name']}\n\n"
        
        if sections['abstract']:
            structure += "#### Abstract Example\n\n"
            structure += f"```\n{sections['abstract'][:500]}...\n```\n\n"
        
        if sections['methodology']:
            structure += "#### Methodology Example\n\n"
            structure += f"```\n{sections['methodology'][:500]}...\n```\n\n"
        
        if sections['conclusion']:
            structure += "#### Conclusion Example\n\n"
            structure += f"```\n{sections['conclusion'][:500]}...\n```\n\n"
    
    # Save to file
    with open(output_file, 'w', encoding='utf-8') as file:
        file.write(structure)
    
    print(f"\nReport structure saved to {output_file}")
    
    return structure

def generate_template(sections, output_path):
    """Generate a template file for a single report"""
    template = f"# {sections.get('title', 'Capstone Report')}\n\n"
    
    if 'abstract' in sections:
        template += "## Abstract\n\n"
        template += f"{sections['abstract'][:300]}...\n\n"
    
    if 'table_of_contents' in sections:
        template += "## Table of Contents\n\n"
        template += f"{sections['table_of_contents'][:300]}...\n\n"
    
    if 'introduction' in sections:
        template += "## Introduction\n\n"
        template += f"{sections['introduction'][:300]}...\n\n"
    
    if 'methodology' in sections:
        template += "## Methodology\n\n"
        template += f"{sections['methodology'][:300]}...\n\n"
    
    if 'conclusion' in sections:
        template += "## Conclusion\n\n"
        template += f"{sections['conclusion'][:300]}...\n\n"
    
    if 'references' in sections:
        template += "## References\n\n"
        template += f"{sections['references'][:300]}...\n\n"
    
    # Save to file
    with open(output_path, 'w', encoding='utf-8') as file:
        file.write(template)

def main():
    # Directory containing the extracted text files
    text_dir = os.path.join(os.getcwd(), 'extracted_text')
    
    # Output directory for the template
    output_dir = os.path.join(os.getcwd(), 'report_template')
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all text files
    text_files = [f for f in os.listdir(text_dir) if f.endswith('.txt')]
    all_sections = []
    
    # Process each text file
    for text_file in text_files:
        text_file_path = os.path.join(text_dir, text_file)
        print(f"Processing {text_file}...")
        
        try:
            # Extract sections from the text file
            sections = extract_sections(text_file_path)
            all_sections.append(sections)
            
            # Generate a template based on the extracted sections
            template_path = os.path.join(output_dir, f"{os.path.splitext(text_file)[0]}_template.md")
            generate_template(sections, template_path)
            
            print(f"Template generated at {template_path}")
        except Exception as e:
            print(f"Error processing {text_file}: {e}")
    
    # Create a combined template with examples from all reports
    if all_sections:
        output_file = os.path.join(output_dir, 'capstone_report_structure.md')
        create_report_structure(all_sections, output_file)
    else:
        print("No sections were successfully extracted. Cannot create combined template.")

if __name__ == "__main__":
    main()
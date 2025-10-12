import os
import re
import argparse
from datetime import datetime

def load_template(template_path):
    """Load the template file"""
    with open(template_path, 'r', encoding='utf-8') as file:
        return file.read()

def replace_placeholders(template, project_info):
    """Replace placeholders in the template with actual project information"""
    # Replace basic placeholders
    content = template
    content = content.replace('[Your Project Title]', project_info.get('title', ''))
    content = content.replace('[Your Name]', project_info.get('author', ''))
    content = content.replace('[Current Academic Year]', project_info.get('academic_year', ''))
    content = content.replace('[Supervisor Names]', project_info.get('supervisors', ''))
    content = content.replace('[Company/Organization Name]', project_info.get('organization', ''))
    
    # Replace other placeholders if provided
    for key, value in project_info.items():
        placeholder = f'[{key}]'
        if placeholder in content:
            content = content.replace(placeholder, value)
    
    return content

def generate_report(template_path, output_path, project_info):
    """Generate a new report based on the template and project information"""
    # Load template
    template = load_template(template_path)
    
    # Replace placeholders
    content = replace_placeholders(template, project_info)
    
    # Save to output file
    with open(output_path, 'w', encoding='utf-8') as file:
        file.write(content)
    
    print(f"Report generated successfully at: {output_path}")

def get_user_input():
    """Get project information from user input"""
    project_info = {}
    
    print("\nPlease provide the following information for your capstone report:")
    project_info['title'] = input("Project Title: ")
    project_info['author'] = input("Your Name: ")
    project_info['academic_year'] = input(f"Academic Year (default: {datetime.now().year-1}/{datetime.now().year}): ") or f"{datetime.now().year-1}/{datetime.now().year}"
    project_info['supervisors'] = input("Supervisor Names (comma separated): ")
    project_info['organization'] = input("Collaborating Organization/Company: ")
    
    # Optional additional information
    print("\nOptional information (press Enter to skip):")
    project_info['keywords'] = input("Keywords (comma separated): ")
    
    return project_info

def main():
    parser = argparse.ArgumentParser(description='Generate a capstone report from template')
    parser.add_argument('--template', default='capstone_report_template.md', help='Path to template file')
    parser.add_argument('--output', help='Output file path')
    parser.add_argument('--interactive', action='store_true', help='Use interactive mode to input project details')
    
    # Add arguments for common project info
    parser.add_argument('--title', help='Project title')
    parser.add_argument('--author', help='Author name')
    parser.add_argument('--year', help='Academic year')
    parser.add_argument('--supervisors', help='Supervisor names (comma separated)')
    parser.add_argument('--organization', help='Collaborating organization/company')
    
    args = parser.parse_args()
    
    # Get template path
    template_path = os.path.abspath(args.template)
    if not os.path.exists(template_path):
        print(f"Error: Template file not found at {template_path}")
        return
    
    # Get project information
    if args.interactive:
        project_info = get_user_input()
    else:
        project_info = {
            'title': args.title or 'Capstone Project Title',
            'author': args.author or 'Student Name',
            'academic_year': args.year or f"{datetime.now().year-1}/{datetime.now().year}",
            'supervisors': args.supervisors or 'Supervisor Name',
            'organization': args.organization or 'Organization Name'
        }
    
    # Get output path
    if args.output:
        output_path = os.path.abspath(args.output)
    else:
        # Generate a default output filename based on the project title
        safe_title = re.sub(r'[^\w\s-]', '', project_info['title']).strip().replace(' ', '_')
        output_path = os.path.abspath(f"{safe_title}_report.md")
    
    # Generate the report
    generate_report(template_path, output_path, project_info)

if __name__ == "__main__":
    main()
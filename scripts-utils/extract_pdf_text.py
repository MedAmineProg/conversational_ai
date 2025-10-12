import os
import PyPDF2

def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file"""
    text = ""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            num_pages = len(pdf_reader.pages)
            
            print(f"Processing {os.path.basename(pdf_path)} - {num_pages} pages")
            
            for page_num in range(num_pages):
                page = pdf_reader.pages[page_num]
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- Page {page_num + 1} ---\n{page_text}"
                else:
                    text += f"\n--- Page {page_num + 1} - No extractable text ---\n"
                    
            return text
    except Exception as e:
        return f"Error extracting text from {pdf_path}: {str(e)}"

def save_text_to_file(text, output_path):
    """Save extracted text to a file"""
    try:
        with open(output_path, 'w', encoding='utf-8') as file:
            file.write(text)
        print(f"Text saved to {output_path}")
        return True
    except Exception as e:
        print(f"Error saving text to {output_path}: {str(e)}")
        return False

def main():
    # Directory containing PDF files
    pdf_dir = os.path.join(os.getcwd(), "report examples")
    output_dir = os.path.join(os.getcwd(), "extracted_text")
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")
    
    # Process each PDF file in the directory
    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        print(f"No PDF files found in {pdf_dir}")
        return
    
    print(f"Found {len(pdf_files)} PDF files to process")
    
    for pdf_file in pdf_files:
        pdf_path = os.path.join(pdf_dir, pdf_file)
        output_filename = os.path.splitext(pdf_file)[0] + ".txt"
        output_path = os.path.join(output_dir, output_filename)
        
        print(f"\nExtracting text from {pdf_file}...")
        extracted_text = extract_text_from_pdf(pdf_path)
        
        if extracted_text:
            save_text_to_file(extracted_text, output_path)

if __name__ == "__main__":
    main()
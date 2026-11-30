
from pathlib import Path
import requests

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. PDF source URLs
PDF_SOURCES = {
    "sebi_financial_education.pdf": "https://investor.sebi.gov.in/pdf/downloadable-documents/Financial%20Education%20Booklet%20-%20English.pdf",

    "gst_ready_reckoner.pdf": "https://a2ztaxcorp.net/wp-content/uploads/2025/09/CBIC-GST-Ready-Reckoner-indicating-updated-Central-Goods-and-Services-Tax-CGST-rates-on-goods.pdf",
}


# 2. Local document storage directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"


# 3. Download, load and split documents
def load_and_split_documents():

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    documents = []

    for filename, url in PDF_SOURCES.items():

        pdf_path = DOCUMENTS_DIR / filename

        # Download PDF if it doesn't exist
        if not pdf_path.exists():

            print(f"Downloading {filename}...")

            response = requests.get(url, timeout=60)
            response.raise_for_status()

            if not response.content.startswith(b"%PDF-"):
                raise ValueError(f"Invalid PDF file: {filename}")

            pdf_path.write_bytes(response.content)

            print(f"Downloaded successfully: {filename}")

        else:
            print(f"Using existing PDF: {filename}")

        # Extract text from PDF
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        for page in pages:
            page.metadata["source_file"] = filename
            page.metadata["source_url"] = url

        documents.extend(pages)

        print(f"Loaded {len(pages)} pages from {filename}")

    # 4. Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    print(f"\nTotal pages loaded: {len(documents)}")
    print(f"Total chunks created: {len(chunks)}")

    return chunks

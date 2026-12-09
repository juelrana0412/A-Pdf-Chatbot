from app.ingestion.pdf_extractor import PDFExtractor


PDF_PATH = "data/Machine_Learning_Essentials.pdf"
OUTPUT_PATH = "extracted/pages.jsonl"


def main():
    print("Starting PDF extraction...")

    extractor = PDFExtractor(PDF_PATH)

    pages = extractor.save_jsonl(OUTPUT_PATH)

    empty_pages = [
        page["page"]
        for page in pages
        if not page["text"]
    ]

    print("\n========== EXTRACTION REPORT ==========")
    print(f"Total pages: {len(pages)}")
    print(f"Successful pages: {len(pages) - len(empty_pages)}")
    print(f"Empty pages: {empty_pages}")

    if pages:
        print("\nFirst page preview:")
        print(pages[0]["text"][:500])

    print("\nPDF extraction completed!")


if __name__ == "__main__":
    main()
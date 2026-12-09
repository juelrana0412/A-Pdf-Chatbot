
from app.ingestion.table_extractor import TableExtractor


PDF_PATH = "data/Machine_Learning_Essentials.pdf"
OUTPUT_PATH = "extracted/tables.json"


def main():

    print("Starting table extraction...")

    extractor = TableExtractor(PDF_PATH)

    results = extractor.save_json(OUTPUT_PATH)

    print("\n========== TABLE EXTRACTION REPORT ==========")

    for table in results:

        print(
            f"\n{table['label']} | "
            f"Page: {table['page']}"
        )

        print(f"Status: {table['status']}")

        print(
            f"Quality Score: "
            f"{table['quality_score']}/100"
        )

        if table["status"] == "extracted":

            print(f"Rows: {table['row_count']}")
            print(f"Columns: {table['column_count']}")

            print(f"Headers: {table['headers']}")

        else:
            print(f"Reason: {table['reason']}")

    print("\nTable extraction completed!")


if __name__ == "__main__":
    main()

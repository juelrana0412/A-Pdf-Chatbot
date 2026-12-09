
from app.ingestion.figure_processor import FigureProcessor


PDF_PATH = "data/Machine_Learning_Essentials.pdf"

OUTPUT_PATH = "extracted/figures.json"

FIGURE_DIR = "extracted/figures"


def main():

    print("Starting figure extraction...")

    processor = FigureProcessor(
        pdf_path=PDF_PATH,
        output_dir=FIGURE_DIR
    )

    figures = processor.save_json(OUTPUT_PATH)

    print("\n========== FIGURE EXTRACTION REPORT ==========")

    for figure in figures:

        print(f"\n{figure['label']}")
        print(f"Page: {figure['page']}")
        print(f"Caption: {figure['caption']}")
        print(f"Image: {figure['image_path']}")

    print("\nFigure extraction completed!")


if __name__ == "__main__":
    main()

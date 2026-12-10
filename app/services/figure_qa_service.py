from app.retrieval.figure_retriever import FigureRetriever
from app.services.vision_service import VisionService


class FigureQAService:

    def __init__(self):

        self.retriever = FigureRetriever()
        self.vision = VisionService()

    def answer(self, query: str):

        figures = self.retriever.retrieve(
            query,
            top_k=1
        )

        if not figures:
            return {
                "success": False,
                "message": (
                    "No sufficiently relevant figure was found "
                    "in the PDF."
                ),
                "sources": []
            }

        results = []

        for figure in figures:

            context = (
                f"Figure: {figure['label']}\n"
                f"Page: {figure['page']}\n"
                f"Caption: {figure['caption']}\n"
                f"User question: {query}"
            )

            explanation = self.vision.explain_image(
                image_path=figure["image_path"],
                context=context
            )

            results.append({
                "figure_id": figure["label"],
                "page": figure["page"],
                "caption": figure["caption"],
                "image_path": figure["image_path"],
                "similarity_score": figure["similarity_score"],
                "answer": explanation
            })

        return {
            "success": True,
            "sources": results
        }
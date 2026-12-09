
import ollama

from pathlib import Path


class VisionService:

    def __init__(self, model="qwen2.5vl:3b"):
        self.model = model

    def explain_image(self, image_path: str, context: str = "") -> str:

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        prompt = f"""
You are analyzing a figure from a Machine Learning textbook.

Use the image and the provided document context to explain it.

Instructions:
1. Identify the main components.
2. Explain the relationships between components.
3. Describe the workflow or concept.
4. Explain the main idea.
5. Do not invent information that is not supported by the image or context.

Document context:
{context}

Provide a clear and structured explanation.
"""

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [str(path)]
                }
            ]
        )

        return response["message"]["content"]

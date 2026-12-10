
import ollama

from pathlib import Path
import os


class VisionService:

    def __init__(self, model="qwen2.5vl:3b"):
        self.model = model
        self.client = ollama.Client(
            host=os.getenv(
                "OLLAMA_HOST",
                "http://host.docker.internal:11434"
            )
        )

    def explain_image(
        self,
        image_path: str,
        context: str = ""
    ) -> str:

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        prompt = f"""
You are a careful visual analyst for a Machine Learning textbook.

Your task is to analyze and explain the provided figure using
the actual visual evidence and document context.

DOCUMENT CONTEXT:
{context}

STRICT INSTRUCTIONS:

1. Analyze the actual image carefully before answering.

2. Identify visible:
   - Titles and captions
   - Labels and text
   - Values and numbers
   - Shapes and components
   - Arrows and connecting lines
   - Legends and symbols

3. Follow arrows in their actual direction.

4. For decision trees:
   - Identify the root node.
   - Read each decision condition.
   - Follow the correct branch.
   - Continue until reaching a leaf node.
   - Report the actual final decision shown in the figure.
   - Never guess a decision.

5. For charts and graphs:
   - Identify axes and their labels.
   - Explain the visible data and trends.
   - Do not invent numerical values.

6. For diagrams and workflows:
   - Explain the visible components.
   - Describe their actual connections and sequence.
   - Do not add missing steps.

7. Use the document context to understand the figure,
   but do not treat the caption as a substitute for visual evidence.

8. Never invent labels, values, relationships, or conclusions.

9. If a label or value is unreadable, explicitly mention that.

10. If the figure does not contain enough evidence to answer,
    clearly say that the information cannot be determined
    from this figure.

11. Do not replace visual evidence with assumptions
    based on general machine learning knowledge.

RESPONSE FORMAT:

### Figure Overview
Briefly describe what the figure shows.

### Main Components
List the visible components and their labels.

### Relationships
Explain the connections, arrows, and relationships
that are actually visible.

### Detailed Explanation
Explain the figure step by step using visual evidence.

### Main Idea
Summarize the key message supported by the figure.

Be accurate, concise, and evidence-based.
"""

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [str(path)]
                }
            ],
            options={
                "temperature": 0
            }
        )

        return response["message"]["content"]

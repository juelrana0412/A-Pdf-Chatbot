
from groq import Groq

from app.config import GROQ_API_KEY, GROQ_MODEL


class LLMService:

    def __init__(self):

        self.client = Groq(api_key=GROQ_API_KEY)
        self.model = GROQ_MODEL

        self.system_prompt = """
You are a precise PDF-based question-answering assistant.

Follow these rules:

- Use only the information provided in the user prompt.
- Never invent facts, formulas, or mathematical relationships.
- Write mathematical expressions using valid LaTeX.
- Use \\( ... \\) for inline mathematics.
- Use \\[ ... \\] for display mathematics.
- Never insert semicolons between mathematical symbols.
- Use correct subscripts, superscripts, fractions,
  Greek letters, and mathematical operators.
- Keep answers clear, concise, and non-repetitive.
- If information is missing, explicitly say so.
"""

    # ----------------------------------------
    # NORMAL RESPONSE
    # ----------------------------------------

    def generate_response(self, prompt):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self.system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_completion_tokens=1024,
            stream=False
        )

        return response.choices[0].message.content

    # ----------------------------------------
    # STREAMING RESPONSE
    # ----------------------------------------

    def stream_response(self, prompt):

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self.system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_completion_tokens=1024,
            stream=True
        )

        for chunk in stream:

            if not chunk.choices:
                continue

            content = chunk.choices[0].delta.content

            if content:
                yield content


# ----------------------------------------
# TEST
# ----------------------------------------

if __name__ == "__main__":

    llm = LLMService()

    prompt = "Explain machine learning in simple terms."

    print("\nNormal Response:\n")

    response = llm.generate_response(prompt)

    print(response)

    print("\nStreaming Response:\n")

    for token in llm.stream_response(prompt):

        print(token, end="", flush=True)

    print()

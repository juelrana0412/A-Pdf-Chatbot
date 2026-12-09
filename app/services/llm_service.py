
from groq import Groq

from app.config import GROQ_API_KEY, GROQ_MODEL


class LLMService:

    def __init__(self):
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model = GROQ_MODEL

    def generate_response(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0.2,
            max_completion_tokens=1024,
        )

        return response.choices[0].message.content


if __name__ == "__main__":

    llm = LLMService()

    response = llm.generate_response(
        "Explain machine learning in simple terms."
    )

    print("\nGroq Response:\n")
    print(response)

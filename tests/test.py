
from app.services.qa_service import QAService

qa = QAService(top_k=5)

questions = [
    "What is machine learning?",
    "Explain Figure 1.5.1",
    "Explain Table 1.2.1",
    "What is 25 * 4?"
]

for question in questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    result = qa.answer(question)

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(source)

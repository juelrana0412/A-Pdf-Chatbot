from fastapi import FastAPI

app = FastAPI(
    title="NidusLab PDF Chatbot",
    description="AI-powered PDF Question Answering System",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "NidusLab PDF Chatbot API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
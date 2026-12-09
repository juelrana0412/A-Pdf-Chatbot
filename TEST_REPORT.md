
# Test Report

## Project
NidusLab PDF Chatbot

## Testing Framework
- pytest
- FastAPI TestClient
- httpx

## Test Results

| Test Case | Status |
|---|---|
| Home endpoint | PASS |
| Machine Learning question | PASS |
| Calculation question | PASS |
| Empty question validation | PASS |
| Missing question validation | PASS |
| Invalid request type | PASS |
| Question length limit | PASS |

## Summary

- Total Tests: 7
- Passed: 7
- Failed: 0
- Execution Time: 5.00 seconds

## Conclusion

All 7 automated tests passed successfully.
The API endpoints, RAG question-answering functionality,
calculation functionality, and request validations
worked as expected during testing.

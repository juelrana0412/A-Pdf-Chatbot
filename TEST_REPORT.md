# Test Report — PDF Chatbot

## 1. Project Overview

**Project:** NidusLab PDF Chatbot

**Testing Purpose:** To evaluate text-based question answering, mathematical calculations, figure understanding, table retrieval, and API functionality.

**Test Dataset:** `Machine_Learning_Essentials.pdf`

## 2. Manual Testing

### A. Text-Based Question Answering

**Test Case 1**

- **Question:** What is Machine Learning?
- **Expected Result:** The chatbot should retrieve relevant textbook content and explain the concept.
- **Actual Result:** Record the answer returned by the application.

**Output Screenshot:**

![Text Question 1 Screenshot](screenshot/p1.png)

**Test Case 2**

- **Question:** What is the difference between supervised and unsupervised learning?
- **Expected Result:** The chatbot should provide a relevant comparison based on the textbook.
- **Actual Result:** Record the answer returned by the application.

**Output Screenshot:**

![Text Question 2 Screenshot](screenshot/p2.png)

### B. Mathematical Calculation

**Test Case 1**

- **Question:** Calculate `40 + 2.1 * 70`.
- **Expected Result:** `187.0`
- **Actual Result:** `187.0`
- **Status:** PASS

**Output Screenshot:**

![Calculation Question 1 Screenshot](screenshot/p3.png)

**Test Case 2**

- **Question:** Calculate `40 - 2.1 * 70`.
- **Expected Result:** `-107.0`
- **Actual Result:** `-107.0`
- **Status:** PASS

**Output Screenshot:**

![Calculation Question 2 Screenshot](screenshot/p4.png)

### C. Figure-Based Question Answering

**Test Case 1**

- **Question:** Explain Figure 3.3.1. Which polynomial regression model represents underfitting, good fitting, and overfitting?
- **Expected Result:** Identify degree 1 as underfitting, degree 3 as a good fit, and degree 12 as overfitting.
- **Actual Result:** Record the vision model's response.

**Output Screenshot:**

![Figure Question 1 Screenshot](screenshot/p5_1.png)
![Figure Question 1 Screenshot](screenshot/p5_2.png)

**Test Case 2**

- **Question:** In Figure 7.1.1, if income is above 40k and debt ratio is 0.5, will the loan be approved?
- **Expected Result:** Follow the decision tree. A debt ratio above 0.45 leads to rejection if the applicant reaches that branch. Guarantor information is also relevant.
- **Actual Result:** Record whether the application correctly follows the decision tree and handles the missing guarantor information.

**Output Screenshot:**

![Figure Question 2 Screenshot](screenshot/p6.png)

### D. Table-Based Question Answering

**Test Case 1**

- **Question:** What are the main differences between k-NN and Naïve Bayes in Table 6.2.1?
- **Expected Result:** Retrieve the table and explain the differences using its extracted columns and rows.
- **Actual Result:** Record the answer and check whether the columns are correctly aligned.

**Output Screenshot:**

![Table Question 1 Screenshot](screenshot/p7.png)

**Test Case 2**

- **Question:** What does Table A.1.1 explain about the practical characteristics of machine learning algorithms?
- **Expected Result:** Explain the five comparison criteria: interpretability, scaling requirements, scalability to big data, and suitability for different problems, along with the algorithm column.
- **Actual Result:** Record the answer. The available extracted representation contains column descriptions but may not contain all algorithm entries.

**Output Screenshot:**

![Table Question 2 Screenshot](screenshot/p8.png)

## 3. Three Observed Mistakes and Their Reasons

### Mistake 1: Incorrect Table Cell Alignment

**Observed Issue:** Some extracted tables contain incorrectly aligned columns, merged cells, or split rows.

**Example:** Table 6.2.1 and Table A.1.1.

**Reason:**
- Sometimes, text in a single row is split into multiple lines, causing extra rows during extraction.
- If there is space between columns, the algorithm sometimes treats it as a separate column.
- If a table does not have clear boundaries, the algorithm sometimes fails to detect the correct table boundaries.

**Impact:** The LLM may associate a value with the wrong column and generate an incorrect answer.

### Mistake 2: Incomplete Table Information

**Observed Issue:** For defferent headings and formatting in the PDF, the LLM sometimes fails to identify the correct table reference. It may provide the page number but does not recognize or treat the content as a table.

**Example:** Table A.1.1

**Reason:** The table structure and its reference are not clearly identified during extraction, making it difficult for the LLM to distinguish the table from surrounding content.

**Impact:** The chatbot cannot reliably answer questions requiring specific algorithm comparisons from this incomplete data.

### Mistake 3: Figure Reference Missing During Retrieval

**Observed Issue:** When I do not provide a specific figure reference, the LLM sometimes fails to identify the relevant figure and cannot answer the question correctly.

**Example:** Every figure

**Reason:** When I ask a question about a figure without providing its figure number or reference, the LLM sometimes fails to identify which figure contains the relevant information. Since the figures are processed and stored as separate image

**Impact:** LLM can not understand the context of the question and can generate irrelevant or incorrect answers.

## 4. Automated Test Results

**Testing Framework:**
- pytest
- FastAPI TestClient
- httpx

![Text Question 1 Screenshot](screenshot/pt.png)

### Automated Test Summary

| Metric | Result |
|---|---:|
| Total Tests | 13 |
| Passed | 13 |
| Failed | 0 |
| Warning | 2 |
| Execution Time | 65.25s seconds |
| Pass Rate | 100% |

**Result:** All automated tests passed successfully.


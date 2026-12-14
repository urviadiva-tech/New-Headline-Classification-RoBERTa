# News Headline Classification using RoBERTa

### Comparative Analysis of Traditional Machine Learning and Transformer-Based NLP Models

A Python-based Natural Language Processing (NLP) project that classifies news headlines into four categories using traditional Machine Learning algorithms and a fine-tuned RoBERTa transformer model.

The project compares TF-IDF-based classification models with transformer-based deep learning and performs detailed error analysis to understand model performance.

---

### Project Overview

News classification plays an important role in organizing large volumes of digital information.

This project develops a news headline classification system using the AG News dataset. It evaluates traditional Machine Learning algorithms and fine-tunes RoBERTa to identify the most effective approach.

The project also includes model comparison, confusion matrix analysis, classification error analysis and an interactive Power BI dashboard.

### Objectives

- Explore and preprocess the AG News dataset.
- Implement traditional Machine Learning classification algorithms.
- Fine-tune RoBERTa using different training sample sizes.
- Compare model performance using evaluation metrics.
- Analyse misclassified headlines and classification errors.
- Visualize model performance through Power BI.

---

### Dataset Description

**Dataset:** AG News
**Dataset Source:** [AG News Dataset – Hugging Face](https://huggingface.co/datasets/fancyzhx/ag_news)

| Dataset | Records |
|---|---:|
| Training Data | 120,000 |
| Testing Data | 7,600 |
| Total Records | 127,600 |

### News Categories

| Label | Category |
|---|---|
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

The dataset contains four balanced news categories, making it suitable for multi-class text classification.

---

### Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | Jupyter Notebook, Google Colab |
| Data Processing | Pandas, NumPy |
| NLP | NLTK, TF-IDF |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Transformer Model | RoBERTa |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Microsoft Power BI |
| Model Evaluation | Classification Report, Confusion Matrix |

---

### Project Workflow

1. **Data Loading:** Load the AG News training and testing datasets.
2. **Data Exploration:** Examine dataset structure, class distribution and sample headlines.
3. **Text Preprocessing:** Clean and prepare text data for traditional Machine Learning models.
4. **Feature Extraction:** Convert text into numerical features using TF-IDF.
5. **Traditional ML Models:** Train Logistic Regression, Naïve Bayes and SVM.
6. **RoBERTa Fine-Tuning:** Fine-tune `roberta-base` using 25K and 80K training samples.
7. **Model Evaluation:** Evaluate models using accuracy, precision, recall, F1-score and confusion matrices.
8. **Error Analysis:** Examine misclassified headlines and category-wise error rates.
9. **Custom Prediction:** Test the final RoBERTa model using a custom news headline.
10. **Dashboard Development:** Visualize results using Power BI.

---

### Machine Learning Models

Three traditional Machine Learning algorithms were implemented using TF-IDF features.

#### 1. Logistic Regression

A supervised classification algorithm used to predict the news category based on extracted text features.

#### 2. Multinomial Naïve Bayes

A probabilistic classification algorithm commonly used for text classification tasks.

#### 3. Support Vector Machine (SVM)

A classification algorithm that identifies optimal decision boundaries between news categories.

---

### RoBERTa Fine-Tuning

The project uses `roberta-base`, a transformer-based language model, for contextual text understanding and news classification.

Two experiments were conducted:

| Parameter | Experiment 1 | Experiment 2 |
|---|---:|---:|
| Training Samples | 25,000 | 80,000 |
| Epochs | 3 | 3 |
| Batch Size | 16 | 16 |
| Learning Rate | 2e-5 | 2e-5 |
| Maximum Sequence Length | 128 | 128 |
| Validation Samples | 24,000 | 24,000 |
| Test Samples | 7,600 | 7,600 |

Both experiments used the same validation and test datasets for comparison.

---

### Model Performance Comparison

The following table presents the test accuracy achieved by each model.

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 91.39% |
| Multinomial Naïve Bayes | 90.03% |
| SVM | 91.33% |
| RoBERTa (25K) | 93.46% |
| **RoBERTa (80K)** | **94.38%** |

### Model Accuracy Comparison

![Model Accuracy Comparison](assets/model_accuracy_comparison.png)

### Impact of Training Data Size

Increasing the RoBERTa training sample size from 25K to 80K improved test accuracy from 93.46% to 94.38%.

#### RoBERTa 25K Experiment

![RoBERTa 25K Results](assets/roberta_25k_results.png)

#### RoBERTa 80K Experiment

![RoBERTa 80K Results](assets/roberta_80k_results.png)

---

### Model Evaluation

The best-performing model was RoBERTa fine-tuned using 80K training samples.

### Evaluation Results

| Metric | Accuracy |
|---|---:|
| Validation Accuracy | 94.70% |
| Test Accuracy | 94.38% |

### Confusion Matrix

The following confusion matrix shows the test-set predictions made by the RoBERTa 80K model.

| Actual / Predicted | World | Sports | Business | Sci/Tech |
|---|---:|---:|---:|---:|
| World | 1802 | 15 | 45 | 38 |
| Sports | 7 | 1881 | 6 | 6 |
| Business | 41 | 9 | 1687 | 163 |
| Sci/Tech | 38 | 5 | 54 | 1803 |

---

### Error Analysis

Error analysis was performed on the predictions generated by the RoBERTa 80K model.

### Overall Results

| Metric | Count |
|---|---:|
| Total Test Samples | 7,600 |
| Correct Predictions | 7,173 |
| Misclassified Samples | 427 |
| Test Accuracy | 94.38% |

### Category-wise Error Rate

| Category | Error Rate |
|---|---:|
| Business | 11.21% |
| World | 5.16% |
| Sci/Tech | 5.11% |
| Sports | 1.00% |

### Key Observations

- Business headlines had the highest classification error rate.
- Sports was the easiest category to classify, with approximately 1% error.
- Business and Sci/Tech showed noticeable classification overlap.
- 163 Business headlines were incorrectly classified as Sci/Tech.
- RoBERTa achieved its strongest classification performance on Sports headlines.

---

### Power BI Dashboard

An interactive Power BI dashboard was developed to present the project's results.

The dashboard includes:

- Dataset overview and class distribution.
- Model accuracy comparison.
- RoBERTa training data comparison.
- Confusion matrix.
- Category-wise classification error rates.
- Key performance insights.

### Dashboard Preview

![Power BI Dashboard](dashboard/dashboard.png)

The Power BI project file is available in the `dashboard` directory.

---

### Project Structure

```text
News-Headline-Classification-RoBERTa/
│
├── src/
│   └── nlpproject.py
│
├── notebooks/
│   └── NLPminiproject.ipynb
│
├── outputs/
│   ├── final_model_comparison.csv
│   ├── roberta_error_analysis.csv
│   └── roberta_class_error_rate.csv
│
├── assets/
│   ├── model_accuracy_comparison.png
│   ├── roberta_25k_results.png
│   └── roberta_80k_results.png
│
├── dashboard/
│   ├── headlines dashboard.pbix
│   └── dashboard.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

### Installation and Usage

#### 1. Clone the Repository

```bash
git clone https://github.com/urviadiva-tech/New-Headline-Classification-RoBERTa.git
```

#### 2. Navigate to the Project Directory

```bash
cd New-Headline-Classification-RoBERTa
```

#### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 4. Run the Project

Open the Jupyter Notebook:

```bash
jupyter notebook
```

Open `NLPminiproject.ipynb` to explore the complete implementation and saved experimental results.

**Note:** Reproducing the RoBERTa fine-tuning experiments requires suitable computational resources, preferably a GPU.

---

### Key Findings

1. RoBERTa 80K achieved the highest test accuracy of 94.38%.
2. Increasing training data improved RoBERTa performance.
3. RoBERTa outperformed all three traditional TF-IDF-based models.
4. Logistic Regression was the strongest traditional ML model.
5. Business and Sci/Tech headlines showed the greatest classification overlap.
6. Sports had the lowest classification error rate.
7. Error analysis provided insights into the limitations of headline classification.

---

### Future Scope

- Experiment with larger transformer architectures.
- Explore additional NLP preprocessing and augmentation techniques.
- Improve classification of overlapping Business and Sci/Tech headlines.
- Develop a real-time news classification web application.
- Deploy the trained model using FastAPI.
- Integrate explainability techniques for better prediction interpretation.

---

### Author

**Urvi Adivarekar**

Data Science Student

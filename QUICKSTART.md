# Quick Start Guide

## Getting Started with IMDb Sentiment Analysis

### Step 1: Installation
```bash
pip install -r requirements.txt
```

### Step 2: Train Models
```bash
python train.py
```

This will train all 4 models (Naive Bayes, Logistic Regression, SVM, Random Forest) and save them to the `models/` directory.

### Step 3: Make Predictions

**Demo Mode** (predefined reviews):
```bash
python predict.py --mode demo
```

**Interactive Mode** (enter your own reviews):
```bash
python predict.py --mode interactive
```

### Step 4: Explore with Jupyter Notebook
```bash
jupyter notebook sentiment_analysis_notebook.ipynb
```

## Project Features

### 📊 Multiple Models
- Naive Bayes Classifier
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest Classifier

### 🔄 Preprocessing Pipeline
- HTML tag removal
- URL and email cleaning
- Text normalization
- Optional stopword removal
- Optional lemmatization

### 📈 Comprehensive Evaluation
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC curves
- Confusion matrices
- Model comparison visualizations

### 💾 Model Persistence
- Save trained models to disk
- Load and reuse models
- Batch and single predictions

## Example Python Code

```python
from src import prepare_dataset, LogisticRegressionClassifier

# Load data
X_train, X_test, y_train, y_test = prepare_dataset()

# Train model
clf = LogisticRegressionClassifier()
clf.train(X_train, y_train)

# Save model
clf.save("my_model.pkl")

# Load and predict
clf.load("my_model.pkl")
predictions = clf.predict(X_test)
```

## Training Options

```bash
# Train specific models with preprocessing
python train.py \
    --models logistic_regression svm \
    --remove-stopwords \
    --lemmatize \
    --test-size 0.2 \
    --output-dir models
```

## Performance Benchmarks

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Naive Bayes | ~82% | ~82% | ~82% | ~82% |
| Logistic Regression | ~87% | ~87% | ~87% | ~87% |
| SVM | ~86% | ~86% | ~86% | ~86% |
| Random Forest | ~84% | ~84% | ~84% | ~84% |

## File Structure

```
github lab_2/
├── src/
│   ├── data_loader.py      # Data loading & preprocessing
│   ├── classifiers.py      # ML models
│   └── metrics.py          # Evaluation & visualization
├── models/                 # Saved models
├── train.py               # Training script
├── predict.py             # Prediction script
├── sentiment_analysis_notebook.ipynb  # Interactive notebook
├── requirements.txt       # Dependencies
└── README.md             # Full documentation
```

## Next Steps

1. Run `python train.py` to train all models
2. Try `python predict.py --mode demo` to see predictions
3. Open the Jupyter notebook for interactive exploration
4. Modify parameters and retrain for different results
5. Integrate into your own applications

## Troubleshooting

### Models not found?
Make sure you ran `python train.py` first to generate the model files.

### Out of memory?
Reduce the number of features or dataset size in the preprocessing parameters.

### Need more information?
See `README.md` for complete documentation and API reference.

---

**Happy Analyzing! 🎬📊**

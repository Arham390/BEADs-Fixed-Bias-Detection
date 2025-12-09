# BEADs-Fixed-Bias-Detection

# **BEADs — Fixed Bias Detection Notebook**
A complete, production-ready implementation of a **bias detection pipeline** built on top of the **BEADs (Bias Evaluation Across Domains)** dataset.  
This repository includes data loading, preprocessing, model training, evaluation, and inference for detecting biased words or phrases in text using **DeBERTa v3**.

---

## 🚀 **Project Overview**
This project implements a **robust and reproducible bias-detection workflow** using state-of-the-art transformer models.  
The goal is to automatically identify *biased tokens* and *biased spans* in text, enabling downstream tasks like:

- Content moderation  
- Bias analysis in media  
- Fairness auditing  
- Linguistic bias research  

The notebook has been **fixed and improved** to ensure:
- Fully functional dataset loading (with fallbacks)  
- Cleaner preprocessing  
- Proper token alignment for bias spans  
- Efficient GPU-based training  
- Clear logging & visualizations  

---

## 🧠 **Key Features**
✔ **Automatic Dataset Loading** (HuggingFace + local fallback)  
✔ **Bias label extraction** using BEADs’ `Biased words` column  
✔ **Tokenizer + token alignment module**  
✔ **DeBERTa-v3-base** fine-tuning for token classification  
✔ **Training loop** (HF Trainer API) with evaluation  
✔ **F1, Precision, Recall metrics** using `seqeval`  
✔ **Working inference pipeline** for new sentences  
✔ **GPU optimized**  

---

## 📦 **Datasets Used**
This notebook uses the **BEADs** dataset:  
- Contains both human and machine-generated text  
- Includes *explicit biased spans*  
- Supports multi-domain bias annotation  

Your implementation includes:  
- Robust fallback to local CSV/JSON  
- Automations for parsing annotated spans  
- Support for token-level alignment and ground-truth mapping  

---

## 🏗️ **Model Architecture**
- Transformer: **microsoft/deberta-v3-base**  
- Task: **Token Classification**  
- Objective: Detect biased tokens in the input text  
- Loss: Cross-entropy with padding ignored  
- Evaluation: **seqeval** metrics  

---

## 📊 **Training & Evaluation**
The notebook contains:  
- Train/Validation split  
- Tokenizer preprocessing  
- Data collator  
- Model training with HF Trainer  
- Evaluation metrics  
- Visualizations (PCA + t-SNE on embeddings)  

---

## 🧪 **Inference Example**
```python
predict("The committee unfairly dismissed the proposal due to personal views.")

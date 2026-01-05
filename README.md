# 🌱 Crop Recommendation System using Machine Learning

## 📌 Project Overview
The Crop Recommendation System is a machine learning-based web application that helps farmers and agricultural users choose the most suitable crop based on soil nutrients and climatic conditions.

The system uses a **supervised machine learning algorithm (Random Forest Classifier)** trained on agricultural data and is deployed using **Streamlit**, allowing it to run directly in a web browser.

---

## 🎯 Problem Statement
Selecting the right crop is crucial for maximizing agricultural productivity. Farmers often struggle to choose crops due to lack of data-driven insights.  
This project solves that problem by recommending crops using soil and weather parameters.

---

## 🧠 Machine Learning Approach
- **Learning Type**: Supervised Learning  
- **Algorithm Used**: Random Forest Classifier  
- **Task**: Multi-class Classification  

---

## 📊 Dataset Information
- Source: Kaggle – Crop Recommendation Dataset
- File: `crop_data.csv`

### Input Features:
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- Soil pH
- Rainfall

### Output:
- Recommended Crop Name (label)

---

## 🏗️ Project Structure
crop-recommendation/
│
├── app/
│ └── app.py
│
├── data/
│ └── Crop_recommendation.csv
│
├── models/
│ └── crop_model.pkl
│
├── notebook/
│ └── crop_training.ipynb
│
├── styles/
│ └── style.css
│
├── requirements.txt
└── README.md
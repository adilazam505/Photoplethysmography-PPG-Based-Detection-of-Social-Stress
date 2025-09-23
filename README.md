# Photoplethysmography Based Detection of Social Stress

This repository contains code and resources related to the research paper:

**Photoplethysmography Based Detection of Social Stress**  
Published at: *2021 International Conference on Artificial Intelligence (ICAI)*  
Authors: Muhammad Adil Azam, Ayman Zaheer, Muhammad Umar Khan, Madiha Mukhtiar, Zohaib Hassan Naqvi, Sumair Aziz

---

## 📌 Overview
This project implements a machine learning framework for detecting **social stress** using **PPG (Photoplethysmography) signals**.  
The pipeline includes:
1. **Data Acquisition** – PPG signals recorded during normal and stress conditions.  
2. **Preprocessing & Segmentation** – Using **Empirical Mode Decomposition (EMD)** to reduce noise and select IMFs.  
3. **Feature Extraction** – Extracting 25 features (statistical + frequency domain).  
4. **Classification** – Ensemble Classifier (**Bagged Trees**) achieved **92.8% accuracy** using 10-fold cross-validation.

---

## 📂 Repository Structure

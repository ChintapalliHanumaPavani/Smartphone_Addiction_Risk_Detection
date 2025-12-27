# Smartphone Addiction Risk Detection

## Description

Smartphone Addiction Risk Detection is a deep learning–based web application that estimates a user’s smartphone addiction risk level (Low / Medium / High) from their daily phone usage patterns.

The system focuses on **digital wellbeing** and helps users understand whether their current smartphone habits look healthy, borderline, or risky, based on how long they use their phone, what they use it for, and how they feel about that usage.

---

## Features

- Predicts **Low / Medium / High** smartphone addiction risk  
- Uses a **trained deep learning model** on a real smartphone usage and addiction dataset  
- Includes a **rule-based layer** for clearer classification of extreme cases  
- Clean **dark-theme web UI** with:
  - Input form for daily phone habits  
  - Risk-level guide  
  - Result card with risk level, confidence, and advice  
- Runs inside a Python **virtual environment**

---

## Tech Stack

- **Domain:** AI / Deep Learning, Digital Wellbeing  
- **Backend:** Python, Flask, TensorFlow/Keras, scikit-learn  
- **Frontend:** HTML, CSS, JavaScript  
- **Dataset:** Kaggle teen smartphone usage and addiction dataset  
- **Tools:** VS Code, Virtualenv, PowerShell / Terminal

---

## How It Works

1. User enters daily phone usage details  
2. Inputs are preprocessed and sent to the trained deep learning model  
3. Model predicts Low, Medium, or High addiction risk  
4. Rule-based checks adjust extreme cases  
5. Final result is displayed in the UI

---

## How to Run
Clone project and open folder
git clone https://github.com/<your-username>/Smartphone_Addiction_Risk_Detection.git
cd Smartphone_Addiction_Risk_Detection

Create and activate virtual environment
python -m venv venv


Windows (PowerShell):

venv\Scripts\Activate.ps1


macOS / Linux:

source venv/bin/activate

Install dependencies
pip install -r requirements.txt

Add dataset

Download the teen smartphone addiction dataset from Kaggle and place it in:

data/teen_phone_addiction_dataset.csv

Train the model (run once)
python -m app.train_model


This creates the trained model and scaler inside the model folder.

Start the web app
python -m app.server

Open in browser

Go to:

http://127.0.0.1:5000


Fill the form → click Predict Risk to see the result.

---

## Output

The application displays:
- Risk level (Low / Medium / High)  
- Confidence score  
- Advice message based on the predicted risk

Screenshots of output examples are shown below.

---

## Screenshots

![Low Risk Output](screenshots/low_risk.png)
![Medium Risk Output](screenshots/medium_risk.png)
![High Risk Output](screenshots/high_risk.png)

---

## Future Scope

- User login and history tracking  
- Personalized recommendations  
- Automatic phone usage data collection  
- Cloud deployment  
- Improved deep learning models

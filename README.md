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

1. Clone the repository  
2. Create and activate a virtual environment  
3. Install required dependencies  
4. Add dataset to the data folder  
5. Train the model (one time)  
6. Start the Flask server  
7. Open the app in browser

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

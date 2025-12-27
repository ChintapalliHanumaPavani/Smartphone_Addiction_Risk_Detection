const form = document.getElementById("prediction-form");
const resultSection = document.getElementById("result");
const riskLabelSpan = document.getElementById("risk-label");
const confidenceSpan = document.getElementById("confidence");
const adviceDiv = document.getElementById("advice");
const button = document.querySelector(".btn-primary");

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const payload = {
    daily: document.getElementById("daily").value,
    social: document.getElementById("social").value,
    education: document.getElementById("education").value,
    gaming: document.getElementById("gaming").value,
    checks: document.getElementById("checks").value,
    night: document.getElementById("night").value,
    urge: document.getElementById("urge").value
  };

  button.textContent = "Predicting...";
  button.disabled = true;

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();

    button.textContent = "Predict Risk";
    button.disabled = false;

    if (!res.ok) {
      alert(data.error || "Prediction failed");
      return;
    }

    const label = data.class_label || "Unknown";
    const conf = data.confidence || 0;

    riskLabelSpan.textContent = label;
    confidenceSpan.textContent = conf;

    riskLabelSpan.classList.remove("risk-low", "risk-moderate", "risk-high");

    let advice = "";

    switch (label.toLowerCase()) {
      case "low risk":
        riskLabelSpan.classList.add("risk-low");
        advice = "Your usage looks healthy. Keep balancing study, rest, and limited entertainment.";
        break;
      case "medium risk":
        riskLabelSpan.classList.add("risk-moderate");
        advice = "Warning level. Try reducing late-night use, social media time, and frequent checking.";
        break;
      case "high risk":
        riskLabelSpan.classList.add("risk-high");
        advice = "Strong signs of phone addiction. Consider strict app limits and planned offline time.";
        break;
      default:
        advice = "Unable to determine risk level. Please check your inputs.";
    }

    adviceDiv.textContent = advice;
    resultSection.classList.remove("hidden");
    resultSection.scrollIntoView({ behavior: "smooth" });

  } catch (err) {
    console.error(err);
    alert("Network error. Please check if the server is running.");
    button.textContent = "Predict Risk";
    button.disabled = false;
  }
});

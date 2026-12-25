const form = document.querySelector("#prediction-form");
const result = document.querySelector("#result");
const predictionValue = document.querySelector("#prediction-value");
const errorMessage = document.querySelector("#error");
const submitButton = document.querySelector("#submit-button");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  result.hidden = true;
  errorMessage.hidden = true;
  submitButton.disabled = true;
  submitButton.textContent = "Predicting...";

  const formData = new FormData(form);
  const payload = Object.fromEntries(
    [...formData.entries()].map(([key, value]) => [key, Number(value)])
  );

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Prediction failed");
    }

    predictionValue.textContent = data.formatted_prediction;
    result.classList.remove("result-error");
    result.hidden = false;
  } catch (error) {
    errorMessage.textContent = error.message;
    errorMessage.hidden = false;
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Predict house value";
  }
});

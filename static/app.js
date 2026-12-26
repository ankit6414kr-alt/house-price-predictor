const form = document.querySelector("#prediction-form");
const result = document.querySelector("#result");
const predictionValue = document.querySelector("#prediction-value");
const errorMessage = document.querySelector("#error");
const submitButton = document.querySelector("#submit-button");
const loadingMessage = document.querySelector("#loading-message");

const presets = {
  "bay-area": {
    med_inc: 8.2,
    house_age: 32,
    ave_rooms: 5.8,
    ave_bedrms: 1.1,
    population: 1450,
    ave_occupancy: 2.8,
    latitude: 37.77,
    longitude: -122.42,
  },
  "los-angeles": {
    med_inc: 5.8,
    house_age: 40,
    ave_rooms: 5.2,
    ave_bedrms: 1.1,
    population: 2100,
    ave_occupancy: 3.2,
    latitude: 34.05,
    longitude: -118.24,
  },
  "central-valley": {
    med_inc: 4.1,
    house_age: 28,
    ave_rooms: 6.1,
    ave_bedrms: 1.2,
    population: 1750,
    ave_occupancy: 3.4,
    latitude: 36.74,
    longitude: -119.79,
  },
};

function fillPreset(presetName) {
  const preset = presets[presetName];
  if (!preset) return;

  Object.entries(preset).forEach(([name, value]) => {
    const input = form.elements.namedItem(name);
    if (input) input.value = value;
  });
}

document.querySelectorAll("[data-preset]").forEach((button) => {
  button.addEventListener("click", () => fillPreset(button.dataset.preset));
});

function animatePrediction(value) {
  const duration = 650;
  const start = performance.now();

  function update(now) {
    const progress = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    predictionValue.textContent = `$${Math.round(value * eased).toLocaleString()}`;
    if (progress < 1) requestAnimationFrame(update);
  }

  requestAnimationFrame(update);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  result.hidden = true;
  errorMessage.hidden = true;
  loadingMessage.hidden = true;
  submitButton.disabled = true;
  submitButton.textContent = "Predicting...";
  const loadingTimer = window.setTimeout(() => {
    loadingMessage.hidden = false;
  }, 1000);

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

    animatePrediction(data.prediction);
    result.classList.remove("result-error");
    result.hidden = false;
  } catch (error) {
    errorMessage.textContent = error.message;
    errorMessage.hidden = false;
  } finally {
    window.clearTimeout(loadingTimer);
    loadingMessage.hidden = true;
    submitButton.disabled = false;
    submitButton.textContent = "Predict house value";
  }
});

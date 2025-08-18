// --- Baseline Data and Persona Parameters (Unchanged) ---
const baselineDemand = [
  154.0, 133.0, 114.0, 86.0, 68.0, 64.0, 75.0, 57.0, 59.0, 104.0, 59.0, 58.0, 59.0, 79.0, 75.0, 103.0,
  118.0, 128.0, 161.0, 169.0, 192.0, 234.0, 284.0, 393.0, 575.0, 871.0, 1068.0, 1161.0, 1244.0, 1439.0,
  1474.0, 1362.0, 1350.0, 1313.0, 1297.0, 1211.0, 1206.0, 1272.0, 1212.0, 1149.0, 1103.0, 1157.0, 1182.0,
  1128.0, 1139.0, 1159.0, 1145.0, 1144.0, 1180.0, 1153.0, 1219.0, 1213.0, 1206.0, 1246.0, 1262.0, 1233.0,
  1255.0, 1319.0, 1311.0, 1348.0, 1457.0, 1549.0, 1532.0, 1475.0, 1493.0, 1380.0, 1352.0, 1249.0, 1327.0,
  1309.0, 1307.0, 1316.0, 1320.0, 1304.0, 1269.0, 1162.0, 1034.0, 1005.0, 899.0, 737.0, 726.0, 722.0,
  664.0, 627.0, 573.0, 579.0, 491.0, 422.0, 400.0, 399.0, 313.0, 283.0, 244.0, 202.0, 175.0, 147.0
];

const personaParameters = {
  "plannable_freight": { "vot": 6.09, "schedule_delay_penalty": 0.1, "share": 0.056, "logit_sensitivity": 0.2 },
  "time_critical_freight": { "vot": 30.20, "schedule_delay_penalty": 1000.0, "share": 0.024, "logit_sensitivity": 0.1 },
  "habitual_driver": { "vot": 0.00, "schedule_delay_penalty": 1000.0, "share": 0.092, "logit_sensitivity": 1.0 },
  "business_stressed_driver": { "vot": 30.20, "schedule_delay_penalty": 60.40, "share": 0.184, "logit_sensitivity": 0.3 },
  "pragmatic_commuter": { "vot": 10.28, "schedule_delay_penalty": 13.36, "share": 0.1564, "logit_sensitivity": 0.65 },
  "price_sensitive_other": { "vot": 9.25, "schedule_delay_penalty": 7.4, "share": 0.4876, "logit_sensitivity": 0.6 }
};

// --- Simulation Constants ---
const timeSlotDuration = 900; // 15 minutes in seconds
const numTimeSlots = 96;
const maxToll = 8.0;
const baselineTravelTime = 600; // seconds

// --- State Variables ---
let currentTolls = new Array(numTimeSlots).fill(2.5);

// --- UI Setup (Sliders) ---
const controlsContainer = document.getElementById('controls');
for (let i = 0; i < numTimeSlots; i++) {
  const sliderContainer = document.createElement('div');
  sliderContainer.className = 'slider-container';
  const hours = Math.floor(i / 4);
  const minutes = (i % 4) * 15;
  const timeString = `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}`;
  const label = document.createElement('div');
  label.className = 'slider-label';
  label.innerHTML = `Time ${timeString}: <span id="toll-value-${i}">${currentTolls[i].toFixed(2)}</span>`;
  const slider = document.createElement('input');
  slider.type = 'range';
  slider.min = 0;
  slider.max = maxToll;
  slider.step = 0.1;
  slider.value = currentTolls[i];
  slider.dataset.index = i;
  slider.oninput = (event) => {
    const index = parseInt(event.target.dataset.index);
    currentTolls[index] = parseFloat(event.target.value);
    document.getElementById(`toll-value-${index}`).textContent = currentTolls[index].toFixed(2);
    updateChart();
  };
  sliderContainer.appendChild(label);
  sliderContainer.appendChild(slider);
  controlsContainer.appendChild(sliderContainer);
}


/**
 * Calculates the generalized cost (negative utility) for a travel scenario.
 * @param {number} toll - The toll price for the chosen time slot.
 * @param {number} vot - Value of Time in currency per hour.
 * @param {number} scheduleDelayPenalty - Penalty for departing later than desired, in currency per hour.
 * @param {number} delaySeconds - The schedule delay in seconds (always >= 0).
 * @returns {number} The calculated generalized cost.
 */
function calculateGeneralizedCost(toll, vot, scheduleDelayPenalty, delaySeconds) {
  const votCost = (baselineTravelTime / 3600) * vot;
  const scheduleCost = (delaySeconds / 3600) * scheduleDelayPenalty;
  return votCost + toll + scheduleCost;
}

/**
 * [REVISED] Calculates new demand allowing drivers to shift only to the single next time slot.
 * @returns {number[]} An array representing the final vehicle demand for each time slot.
 */
function calculateNewDemand() {
  const finalDemand = new Array(numTimeSlots).fill(0);

  // For each persona type
  for (const persona in personaParameters) {
    const params = personaParameters[persona];

    // For each original (preferred) time slot 'j'
    for (let j = 0; j < numTimeSlots; j++) {
      const vehiclesToDistribute = baselineDemand[j] * params.share;
      if (vehiclesToDistribute === 0) continue;

      // Handle the last time slot: no place to shift forward to.
      if (j === numTimeSlots - 1) {
        finalDemand[j] += vehiclesToDistribute;
        continue;
      }

      // --- A: Calculate costs for the ONLY two choices: stay or shift one slot ---
      // Choice 1: Stay at the original slot 'j' (no delay)
      const costStay = calculateGeneralizedCost(currentTolls[j], params.vot, params.schedule_delay_penalty, 0);

      // Choice 2: Shift to the next slot 'j+1' (one slot of delay)
      const costShift = calculateGeneralizedCost(currentTolls[j + 1], params.vot, params.schedule_delay_penalty, timeSlotDuration);

      // --- B: Convert costs to probabilities using a Binary Logit Model ---
      // The choice with the lower cost will have the higher probability.
      const expUtilityStay = Math.exp(-params.logit_sensitivity * costStay);
      const expUtilityShift = Math.exp(-params.logit_sensitivity * costShift);
      const totalExpUtility = expUtilityStay + expUtilityShift;

      const probStay = expUtilityStay / totalExpUtility;
      const probShift = expUtilityShift / totalExpUtility; // This is equivalent to 1 - probStay

      // --- C: Distribute the vehicles to the two possible slots ---
      finalDemand[j] += vehiclesToDistribute * probStay;
      finalDemand[j + 1] += vehiclesToDistribute * probShift;
    }
  }
  return finalDemand;
}


// --- Chart.js Setup ---
const ctx = document.getElementById('demandChart').getContext('2d');
const demandChart = new Chart(ctx, {
  type: 'line',
  data: {
    labels: Array.from({ length: numTimeSlots }, (_, i) => {
      const hours = Math.floor(i / 4);
      const minutes = (i % 4) * 15;
      return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}`;
    }),
    datasets: [{
      label: 'Baseline Demand',
      data: baselineDemand,
      borderColor: 'rgba(255, 99, 132, 1)',
      borderWidth: 2,
      pointRadius: 1,
      tension: 0.4
    }, {
      label: 'New Demand',
      data: [], // Initially empty
      borderColor: 'rgba(54, 162, 235, 1)',
      borderWidth: 2,
      pointRadius: 1,
      tension: 0.4
    }]
  },
  options: {
    scales: {
      y: { beginAtZero: true, title: { display: true, text: 'Number of Vehicles' } },
      x: { title: { display: true, text: 'Time of Day' } }
    },
    animation: { duration: 250 },
    maintainAspectRatio: false,
  }
});

// --- Chart Update Logic ---
function updateChart() {
  const newCalculatedDemand = calculateNewDemand();
  demandChart.data.datasets[1].data = newCalculatedDemand;
  demandChart.update();
}

// Perform the first update on page load
updateChart();

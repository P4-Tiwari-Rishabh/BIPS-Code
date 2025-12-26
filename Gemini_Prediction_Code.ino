/*
 * SMART IMPACT CLASSIFIER - FEATURE EXTRACTION MODEL
 * Developed for Sensor-Based Mouthguard (ISM330DLC + SW420)
 */

struct ImpactFeatures {
  float peakAccel;
  float peakGyro;
  float totalEnergy; // Area under the curve (Proxy for Impulse)
  int highIntensityPoints; // Count of points > 35 m/s^2
};

// Classification Results
enum Severity { LOW_20CM, MODERATE_30_40CM, HIGH_50CM, NO_IMPACT };

// Settings
const float NOISE_FLOOR = 15.0;      // Ignore anything below this
const int WINDOW_SIZE = 400;         // Analysis window in ms
const float INTENSITY_THRESHOLD = 35.0; 

void classifyImpact(ImpactFeatures feat) {
  // SMART LOGIC: Weighted Scoring System
  // We use a "Point System" to be adaptive rather than just rigid thresholds
  int score = 0;

  // 1. Evaluate Peak Acceleration
  if (feat.peakAccel > 55.0) score += 40;      // Strong indicator of 50cm
  else if (feat.peakAccel > 45.0) score += 20; // 30-40cm range

  // 2. Evaluate "Chaos Factor" (The pattern of secondary hits)
  // Your 50cm data had a much higher density of sustained high-accel points
  if (feat.highIntensityPoints > 10) score += 30; 
  else if (feat.highIntensityPoints > 3) score += 15;

  // 3. Evaluate Rotational Energy
  if (feat.peakGyro > 9.5) score += 20; // 20cm/30cm often had higher initial gyro spikes
  
  // FINAL CLASSIFICATION based on the "Pattern Weight"
  Serial.println("\n--- Analysis Complete ---");
  Serial.print("Score Calculated: "); Serial.println(score);

  if (score >= 60) {
    Serial.println("RESULT: HIGH SEVERITY (50cm Pattern)");
  } else if (score >= 30) {
    Serial.println("RESULT: MODERATE SEVERITY (30cm-40cm Pattern)");
  } else {
    Serial.println("RESULT: LOW SEVERITY (20cm Pattern)");
  }
}

// This function processes a "chunk" of data points
void processDataStream() {
  ImpactFeatures sessionFeat = {0, 0, 0, 0};
  unsigned long startTime = millis();
  int sampleCount = 0;

  // Loop for the duration of the impact window
  while (millis() - startTime < WINDOW_SIZE) {
    float aSum = readAccel(); // Replace with your ISM330 read function
    float gSum = readGyro();  // Replace with your ISM330 read function

    // Feature 1: Max Peaks
    if (aSum > sessionFeat.peakAccel) sessionFeat.peakAccel = aSum;
    if (gSum > sessionFeat.peakGyro) sessionFeat.peakGyro = gSum;

    // Feature 2: Intensity Density (Smart Adaptation)
    // 50cm hits don't just hit hard; they hit hard REPEATEDLY
    if (aSum > INTENSITY_THRESHOLD) sessionFeat.highIntensityPoints++;

    // Feature 3: Energy Accumulation (Integral)
    sessionFeat.totalEnergy += aSum;
    
    sampleCount++;
    delay(5); // Adjust based on your sensor's ODR (Output Data Rate)
  }

  if (sessionFeat.peakAccel > NOISE_FLOOR) {
    classifyImpact(sessionFeat);
  }
}

void loop() {
  // Digital trigger from SW420 starts the "Smart Analysis"
  if (digitalRead(SW420_PIN) == HIGH) {
    processDataStream();
  }
}

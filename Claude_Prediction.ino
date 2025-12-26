/*
 * ADAPTIVE IMPACT CLASSIFICATION ALGORITHM
 * For Mouthguard Sensor System
 * 
 * This algorithm uses a feature-based classification approach with adaptive thresholds.
 * It analyzes acceleration and gyroscope data to classify impacts as LOW, MODERATE, or HIGH.
 * 
 * Classification Strategy:
 * - Extracts 12 discriminative features from the impact data
 * - Uses weighted decision tree with adaptive threshold learning
 * - Continuously updates decision boundaries based on new data
 * 
 * Input Format: Arrays of timestamp (ms), acceleration (m/s²), gyroscope (rad/s)
 * Output: Impact classification (LOW, MODERATE, HIGH) with confidence score
 */

#include <Arduino.h>

// ==================== CONFIGURATION ====================
#define MAX_DATA_POINTS 150      // Maximum expected data points per impact
#define FEATURE_COUNT 12         // Number of extracted features
#define LEARNING_RATE 0.15       // Adaptive threshold adjustment rate
#define MIN_CONFIDENCE 0.60      // Minimum confidence threshold for classification

// Impact severity levels
enum ImpactLevel {
  LOW_IMPACT = 0,      // 20cm equivalent
  MODERATE_IMPACT = 1, // 30-40cm equivalent  
  HIGH_IMPACT = 2      // 50cm equivalent
};

// ==================== DATA STRUCTURES ====================

// Structure to hold raw impact data
struct ImpactData {
  int numPoints;
  float timestamp[MAX_DATA_POINTS];
  float accel[MAX_DATA_POINTS];
  float gyro[MAX_DATA_POINTS];
};

// Structure to hold extracted features
struct ImpactFeatures {
  // Primary features
  float peakAccel;              // Feature 1: Maximum acceleration
  float peakAccelTime;          // Feature 2: Time of peak acceleration
  float accelAtPeak;            // Feature 3: Acceleration at exact peak
  
  // Secondary peak features
  float secondaryPeakMax;       // Feature 4: Highest secondary peak (after 100ms)
  float secondaryPeakCount;     // Feature 5: Number of secondary peaks >20 m/s²
  float secondaryPeakRatio;     // Feature 6: Secondary max / Primary peak ratio
  
  // Gyroscope features
  float peakGyro;               // Feature 7: Maximum gyroscope value
  float gyroSustainedAvg;       // Feature 8: Average gyro in 100-250ms window
  float gyroEventCount;         // Feature 9: Number of gyro peaks >5 rad/s
  
  // Energy distribution features
  float energyPersistence;      // Feature 10: Ratio of energy after 200ms to total
  float oscillationCount;       // Feature 11: Total number of significant oscillations
  float eventDuration;          // Feature 12: Total duration of event
};

// Adaptive threshold structure
struct AdaptiveThresholds {
  // Thresholds for LOW vs MODERATE
  float lowModerate_peakAccel;
  float lowModerate_secondaryIntensity;
  float lowModerate_gyroActivity;
  float lowModerate_energyPersistence;
  
  // Thresholds for MODERATE vs HIGH
  float moderateHigh_peakAccel;
  float moderateHigh_secondaryIntensity;
  float moderateHigh_gyroActivity;
  float moderateHigh_energyPersistence;
  
  // Confidence tracking
  int totalClassifications;
  float avgConfidence;
};

// Classification result
struct ClassificationResult {
  ImpactLevel level;
  float confidence;
  char description[20];
  ImpactFeatures features;
};

// ==================== GLOBAL VARIABLES ====================

// Initial thresholds based on training data analysis
AdaptiveThresholds thresholds = {
  // LOW vs MODERATE thresholds
  52.0,   // peakAccel (20cm ~53, 30cm ~50)
  18.0,   // secondaryIntensity (20cm has low, 30cm moderate)
  3.5,    // gyroActivity (20cm decays fast, 30cm sustained)
  0.25,   // energyPersistence (20cm front-loaded, 30cm distributed)
  
  // MODERATE vs HIGH thresholds
  54.5,   // peakAccel (40cm ~54, 50cm ~56)
  35.0,   // secondaryIntensity (40cm strong, 50cm very strong)
  5.0,    // gyroActivity (50cm most sustained)
  0.40,   // energyPersistence (50cm most persistent)
  
  // Tracking
  0,      // totalClassifications
  0.0     // avgConfidence
};

// ==================== FEATURE EXTRACTION ====================

/**
 * Extract all discriminative features from raw impact data
 */
ImpactFeatures extractFeatures(ImpactData* data) {
  ImpactFeatures features;
  
  if (data->numPoints < 3) {
    // Insufficient data - return zeros
    memset(&features, 0, sizeof(ImpactFeatures));
    return features;
  }
  
  // Feature 1 & 2 & 3: Peak acceleration and timing
  features.peakAccel = 0;
  features.peakAccelTime = 0;
  int peakIdx = 0;
  
  for (int i = 0; i < data->numPoints; i++) {
    if (data->accel[i] > features.peakAccel) {
      features.peakAccel = data->accel[i];
      features.peakAccelTime = data->timestamp[i];
      peakIdx = i;
    }
  }
  features.accelAtPeak = data->accel[peakIdx];
  
  // Feature 4, 5, 6: Secondary peak analysis (after 100ms)
  features.secondaryPeakMax = 0;
  features.secondaryPeakCount = 0;
  
  for (int i = 0; i < data->numPoints; i++) {
    if (data->timestamp[i] > 100) {
      if (data->accel[i] > features.secondaryPeakMax) {
        features.secondaryPeakMax = data->accel[i];
      }
      if (data->accel[i] > 20.0) {
        features.secondaryPeakCount++;
      }
    }
  }
  
  features.secondaryPeakRatio = features.peakAccel > 0 ? 
                                 features.secondaryPeakMax / features.peakAccel : 0;
  
  // Feature 7: Peak gyroscope
  features.peakGyro = 0;
  for (int i = 0; i < data->numPoints; i++) {
    if (data->gyro[i] > features.peakGyro) {
      features.peakGyro = data->gyro[i];
    }
  }
  
  // Feature 8: Sustained gyroscope activity (100-250ms window)
  float gyroSum = 0;
  int gyroCount = 0;
  for (int i = 0; i < data->numPoints; i++) {
    if (data->timestamp[i] >= 100 && data->timestamp[i] <= 250) {
      gyroSum += data->gyro[i];
      gyroCount++;
    }
  }
  features.gyroSustainedAvg = gyroCount > 0 ? gyroSum / gyroCount : 0;
  
  // Feature 9: Gyroscope event count (peaks >5 rad/s)
  features.gyroEventCount = 0;
  for (int i = 0; i < data->numPoints; i++) {
    if (data->gyro[i] > 5.0) {
      features.gyroEventCount++;
    }
  }
  
  // Feature 10: Energy persistence (ratio of energy after 200ms to total)
  float energyEarly = 0, energyLate = 0;
  for (int i = 0; i < data->numPoints; i++) {
    float energy = data->accel[i] * data->accel[i]; // Energy ~ accel²
    if (data->timestamp[i] <= 200) {
      energyEarly += energy;
    } else {
      energyLate += energy;
    }
  }
  features.energyPersistence = (energyEarly + energyLate) > 0 ? 
                                energyLate / (energyEarly + energyLate) : 0;
  
  // Feature 11: Oscillation count (number of local maxima >15 m/s²)
  features.oscillationCount = 0;
  for (int i = 1; i < data->numPoints - 1; i++) {
    if (data->accel[i] > 15.0 && 
        data->accel[i] > data->accel[i-1] && 
        data->accel[i] > data->accel[i+1]) {
      features.oscillationCount++;
    }
  }
  
  // Feature 12: Event duration
  features.eventDuration = data->numPoints > 0 ? 
                           data->timestamp[data->numPoints - 1] - data->timestamp[0] : 0;
  
  return features;
}

// ==================== CLASSIFICATION ENGINE ====================

/**
 * Calculate composite scores for classification decision
 */
void calculateCompositeScores(ImpactFeatures* f, 
                               float* primaryScore, 
                               float* secondaryScore, 
                               float* gyroScore, 
                               float* energyScore) {
  
  // Primary impact score (peak magnitude)
  *primaryScore = f->peakAccel;
  
  // Secondary impact score (sustained high acceleration)
  *secondaryScore = f->secondaryPeakMax * 0.6 + 
                    f->secondaryPeakCount * 1.5 + 
                    f->secondaryPeakRatio * 20.0;
  
  // Gyroscope complexity score (rotational dynamics)
  *gyroScore = f->peakGyro * 0.8 + 
               f->gyroSustainedAvg * 3.0 + 
               f->gyroEventCount * 1.2;
  
  // Energy persistence score (long-duration activity)
  *energyScore = f->energyPersistence * 50.0 + 
                 f->oscillationCount * 1.8 + 
                 (f->eventDuration / 100.0);
}

/**
 * Classify impact using weighted decision tree with adaptive thresholds
 */
ClassificationResult classifyImpact(ImpactData* data) {
  ClassificationResult result;
  
  // Extract features
  result.features = extractFeatures(data);
  ImpactFeatures* f = &result.features;
  
  // Calculate composite scores
  float primaryScore, secondaryScore, gyroScore, energyScore;
  calculateCompositeScores(f, &primaryScore, &secondaryScore, &gyroScore, &energyScore);
  
  // Decision tree with weighted voting
  int lowVotes = 0, moderateVotes = 0, highVotes = 0;
  float confidence = 0;
  
  // DECISION 1: Primary peak magnitude (Weight: 25%)
  if (primaryScore < thresholds.lowModerate_peakAccel) {
    lowVotes += 25;
  } else if (primaryScore < thresholds.moderateHigh_peakAccel) {
    moderateVotes += 25;
  } else {
    highVotes += 25;
  }
  
  // DECISION 2: Secondary peak intensity (Weight: 30% - MOST DISCRIMINATIVE)
  if (secondaryScore < thresholds.lowModerate_secondaryIntensity) {
    lowVotes += 30;
  } else if (secondaryScore < thresholds.moderateHigh_secondaryIntensity) {
    moderateVotes += 30;
  } else {
    highVotes += 30;
  }
  
  // DECISION 3: Gyroscope activity (Weight: 25%)
  if (gyroScore < thresholds.lowModerate_gyroActivity) {
    lowVotes += 25;
  } else if (gyroScore < thresholds.moderateHigh_gyroActivity) {
    moderateVotes += 25;
  } else {
    highVotes += 25;
  }
  
  // DECISION 4: Energy persistence (Weight: 20%)
  if (energyScore < thresholds.lowModerate_energyPersistence * 100) {
    lowVotes += 20;
  } else if (energyScore < thresholds.moderateHigh_energyPersistence * 100) {
    moderateVotes += 20;
  } else {
    highVotes += 20;
  }
  
  // Determine classification and confidence
  int totalVotes = 100;
  if (lowVotes > moderateVotes && lowVotes > highVotes) {
    result.level = LOW_IMPACT;
    confidence = (float)lowVotes / totalVotes;
    strcpy(result.description, "LOW");
  } else if (moderateVotes > lowVotes && moderateVotes > highVotes) {
    result.level = MODERATE_IMPACT;
    confidence = (float)moderateVotes / totalVotes;
    strcpy(result.description, "MODERATE");
  } else if (highVotes > lowVotes && highVotes > moderateVotes) {
    result.level = HIGH_IMPACT;
    confidence = (float)highVotes / totalVotes;
    strcpy(result.description, "HIGH");
  } else {
    // Tie - use secondary criteria
    if (primaryScore > 54) {
      result.level = HIGH_IMPACT;
      strcpy(result.description, "HIGH");
    } else if (primaryScore > 51) {
      result.level = MODERATE_IMPACT;
      strcpy(result.description, "MODERATE");
    } else {
      result.level = LOW_IMPACT;
      strcpy(result.description, "LOW");
    }
    confidence = 0.5; // Low confidence on tie
  }
  
  result.confidence = confidence;
  
  return result;
}

// ==================== ADAPTIVE LEARNING ====================

/**
 * Update thresholds based on classification results
 * This allows the system to adapt to new impact patterns over time
 */
void updateAdaptiveThresholds(ClassificationResult* result, ImpactLevel confirmedLevel) {
  // Only update if we have reasonable confidence
  if (result->confidence < MIN_CONFIDENCE) {
    return;
  }
  
  ImpactFeatures* f = &result->features;
  float primaryScore, secondaryScore, gyroScore, energyScore;
  calculateCompositeScores(f, &primaryScore, &secondaryScore, &gyroScore, &energyScore);
  
  // If classification matches confirmed level, we're doing well - small adjustment
  // If mismatch, we need to adjust thresholds more significantly
  float adjustmentFactor = (result->level == confirmedLevel) ? LEARNING_RATE : LEARNING_RATE * 2.0;
  
  // Update LOW vs MODERATE boundary
  if (confirmedLevel == LOW_IMPACT || confirmedLevel == MODERATE_IMPACT) {
    if (confirmedLevel == LOW_IMPACT && result->level == MODERATE_IMPACT) {
      // We classified as MODERATE but it was LOW - raise the threshold
      thresholds.lowModerate_peakAccel += adjustmentFactor;
      thresholds.lowModerate_secondaryIntensity += adjustmentFactor * 2;
      thresholds.lowModerate_gyroActivity += adjustmentFactor * 0.5;
      thresholds.lowModerate_energyPersistence += adjustmentFactor * 0.05;
    } else if (confirmedLevel == MODERATE_IMPACT && result->level == LOW_IMPACT) {
      // We classified as LOW but it was MODERATE - lower the threshold
      thresholds.lowModerate_peakAccel -= adjustmentFactor;
      thresholds.lowModerate_secondaryIntensity -= adjustmentFactor * 2;
      thresholds.lowModerate_gyroActivity -= adjustmentFactor * 0.5;
      thresholds.lowModerate_energyPersistence -= adjustmentFactor * 0.05;
    }
  }
  
  // Update MODERATE vs HIGH boundary
  if (confirmedLevel == MODERATE_IMPACT || confirmedLevel == HIGH_IMPACT) {
    if (confirmedLevel == MODERATE_IMPACT && result->level == HIGH_IMPACT) {
      // We classified as HIGH but it was MODERATE - raise the threshold
      thresholds.moderateHigh_peakAccel += adjustmentFactor;
      thresholds.moderateHigh_secondaryIntensity += adjustmentFactor * 2;
      thresholds.moderateHigh_gyroActivity += adjustmentFactor * 0.5;
      thresholds.moderateHigh_energyPersistence += adjustmentFactor * 0.05;
    } else if (confirmedLevel == HIGH_IMPACT && result->level == MODERATE_IMPACT) {
      // We classified as MODERATE but it was HIGH - lower the threshold
      thresholds.moderateHigh_peakAccel -= adjustmentFactor;
      thresholds.moderateHigh_secondaryIntensity -= adjustmentFactor * 2;
      thresholds.moderateHigh_gyroActivity -= adjustmentFactor * 0.5;
      thresholds.moderateHigh_energyPersistence -= adjustmentFactor * 0.05;
    }
  }
  
  // Update tracking statistics
  thresholds.totalClassifications++;
  thresholds.avgConfidence = (thresholds.avgConfidence * (thresholds.totalClassifications - 1) + 
                              result->confidence) / thresholds.totalClassifications;
}

// ==================== UTILITY FUNCTIONS ====================

/**
 * Print classification results to Serial
 */
void printClassification(ClassificationResult* result) {
  Serial.println("\n===== IMPACT CLASSIFICATION RESULT =====");
  Serial.print("Classification: ");
  Serial.println(result->description);
  Serial.print("Confidence: ");
  Serial.print(result->confidence * 100, 1);
  Serial.println("%");
  
  Serial.println("\n--- Feature Analysis ---");
  Serial.print("Peak Acceleration: ");
  Serial.print(result->features.peakAccel, 2);
  Serial.println(" m/s²");
  
  Serial.print("Peak Time: ");
  Serial.print(result->features.peakAccelTime, 1);
  Serial.println(" ms");
  
  Serial.print("Secondary Peak Max: ");
  Serial.print(result->features.secondaryPeakMax, 2);
  Serial.println(" m/s²");
  
  Serial.print("Secondary Peak Count: ");
  Serial.println((int)result->features.secondaryPeakCount);
  
  Serial.print("Peak Gyroscope: ");
  Serial.print(result->features.peakGyro, 2);
  Serial.println(" rad/s");
  
  Serial.print("Sustained Gyro (100-250ms): ");
  Serial.print(result->features.gyroSustainedAvg, 2);
  Serial.println(" rad/s");
  
  Serial.print("Energy Persistence: ");
  Serial.print(result->features.energyPersistence * 100, 1);
  Serial.println("%");
  
  Serial.print("Oscillation Count: ");
  Serial.println((int)result->features.oscillationCount);
  
  Serial.print("Event Duration: ");
  Serial.print(result->features.eventDuration, 1);
  Serial.println(" ms");
  
  Serial.println("========================================\n");
}

/**
 * Print current adaptive thresholds
 */
void printThresholds() {
  Serial.println("\n===== ADAPTIVE THRESHOLDS =====");
  Serial.println("LOW vs MODERATE:");
  Serial.print("  Peak Accel: ");
  Serial.println(thresholds.lowModerate_peakAccel, 2);
  Serial.print("  Secondary Intensity: ");
  Serial.println(thresholds.lowModerate_secondaryIntensity, 2);
  Serial.print("  Gyro Activity: ");
  Serial.println(thresholds.lowModerate_gyroActivity, 2);
  Serial.print("  Energy Persistence: ");
  Serial.println(thresholds.lowModerate_energyPersistence, 3);
  
  Serial.println("\nMODERATE vs HIGH:");
  Serial.print("  Peak Accel: ");
  Serial.println(thresholds.moderateHigh_peakAccel, 2);
  Serial.print("  Secondary Intensity: ");
  Serial.println(thresholds.moderateHigh_secondaryIntensity, 2);
  Serial.print("  Gyro Activity: ");
  Serial.println(thresholds.moderateHigh_gyroActivity, 2);
  Serial.print("  Energy Persistence: ");
  Serial.println(thresholds.moderateHigh_energyPersistence, 3);
  
  Serial.print("\nTotal Classifications: ");
  Serial.println(thresholds.totalClassifications);
  Serial.print("Average Confidence: ");
  Serial.print(thresholds.avgConfidence * 100, 1);
  Serial.println("%");
  Serial.println("===============================\n");
}

// ==================== EXAMPLE USAGE ====================

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);
  
  Serial.println("Adaptive Impact Classification System");
  Serial.println("Ready to classify impacts...\n");
  
  // Example: Load impact data and classify
  // In real use, this would come from your sensors
  
  ImpactData testImpact;
  
  // EXAMPLE 1: Simulate a new impact dataset
  // Replace this with actual sensor data in your implementation
  testImpact.numPoints = 10;
  testImpact.timestamp[0] = 0;    testImpact.accel[0] = 10.5;   testImpact.gyro[0] = 1.2;
  testImpact.timestamp[1] = 15;   testImpact.accel[1] = 55.3;   testImpact.gyro[1] = 2.1;
  testImpact.timestamp[2] = 30;   testImpact.accel[2] = 42.1;   testImpact.gyro[2] = 8.5;
  testImpact.timestamp[3] = 120;  testImpact.accel[3] = 38.2;   testImpact.gyro[3] = 6.2;
  testImpact.timestamp[4] = 180;  testImpact.accel[4] = 41.5;   testImpact.gyro[4] = 7.1;
  testImpact.timestamp[5] = 230;  testImpact.accel[5] = 39.8;   testImpact.gyro[5] = 5.8;
  testImpact.timestamp[6] = 280;  testImpact.accel[6] = 28.3;   testImpact.gyro[6] = 4.2;
  testImpact.timestamp[7] = 350;  testImpact.accel[7] = 22.1;   testImpact.gyro[7] = 2.9;
  testImpact.timestamp[8] = 420;  testImpact.accel[8] = 15.7;   testImpact.gyro[8] = 1.5;
  testImpact.timestamp[9] = 500;  testImpact.accel[9] = 10.2;   testImpact.gyro[9] = 0.8;
  
  // Classify the impact
  ClassificationResult result = classifyImpact(&testImpact);
  
  // Print results
  printClassification(&result);
  
  // If you have ground truth (e.g., you know this was a HIGH impact), update thresholds
  // updateAdaptiveThresholds(&result, HIGH_IMPACT);
  
  // Print current thresholds
  printThresholds();
}

void loop() {
  // In your actual implementation:
  // 1. Wait for SW420 vibration sensor trigger
  // 2. Collect ISM330DLC data into ImpactData structure
  // 3. Call classifyImpact() with the data
  // 4. Act on the classification result
  // 5. Optionally update thresholds if you have ground truth
  
  delay(1000);
}

// ==================== INTEGRATION GUIDE ====================
/*
 * HOW TO USE THIS IN YOUR REAL SYSTEM:
 * 
 * 1. DATA COLLECTION:
 *    - When SW420 triggers, start filling ImpactData structure
 *    - Store timestamp (ms), acceleration vector sum, gyro vector sum
 *    - Continue until impact event ends (low vibration for X ms)
 * 
 * 2. CLASSIFICATION:
 *    ClassificationResult result = classifyImpact(&myImpactData);
 * 
 * 3. ACT ON RESULT:
 *    if (result.level == HIGH_IMPACT && result.confidence > 0.7) {
 *      // Trigger alert, log event, etc.
 *    }
 * 
 * 4. ADAPTIVE LEARNING (Optional):
 *    - If you can confirm the actual impact level (e.g., from video review)
 *    - Call updateAdaptiveThresholds(&result, confirmedLevel);
 *    - System will self-improve over time
 * 
 * 5. CALIBRATION:
 *    - Run known impacts (20cm, 30cm, 40cm, 50cm) during setup
 *    - Manually call updateAdaptiveThresholds with confirmed levels
 *    - This personalizes the system to your specific setup
 * 
 * MEMORY USAGE:
 * - ImpactData: ~2400 bytes (150 points × 3 floats × 4 bytes + overhead)
 * - ImpactFeatures: ~48 bytes
 * - AdaptiveThresholds: ~40 bytes
 * - Total: ~2500 bytes (works on Arduino Uno with 2KB SRAM if careful)
 * 
 * OPTIMIZATION TIPS:
 * - Reduce MAX_DATA_POINTS if memory constrained (50-80 points usually sufficient)
 * - Use int16_t for timestamps to save memory
 * - Store accel/gyro as int16_t with scaling factor (e.g., *100)
 */

# CODE INSPECTION REPORT: Hazard Feature Extraction Logic

## FINDINGS

### 1️⃣ **ROWS CREATED: One Row Per YOLO Detection (NOT Per Image)**

**For Hazardous (Merged Fire/Smoke) Images:**
```python
# build_rows_for_images() - lines 271-312
for detection in detections:  # ← ONE ROW PER DETECTION
    feature_row = HazardFeatureExtractor.extract(analysis)
    feature_row.update({
        "hazard_label": label_name,  # "hazardous"
        "dataset_label": detection.class_name,  # "fire" or "smoke"
        "yolo_class": detection.class_name,
        "yolo_confidence": float(detection.confidence),
    })
    rows.append(feature_row)
```

✅ **1 detection = 1 hazardous row**
✅ **1 image with 3 fire detections = 3 hazardous rows**
✅ **1 image with 0 detections = 0 rows (excluded)**

---

### 2️⃣ **HAZARDOUS ROWS: Only Actual Fire/Smoke Detections**

**Code Flow (lines 271-283):**
```python
inference_result = predictor._infer(model, str(image_path))
raw_results = unwrap_prediction_results(inference_result)
if not raw_results:
    continue  # ← SKIP: No YOLO result
    
detections: list[Any] = []
for raw_result in raw_results:
    detections.extend(predictor._result_to_detections(raw_result, ...))
    
if not detections:
    continue  # ← SKIP: Zero detections
```

✅ **CONFIRMED:** Only images WITH actual fire/smoke YOLO detections create hazardous rows
✅ **CONFIRMED:** Images with zero detections are completely excluded
✅ **NOT:** Whole image automatically labeled hazardous
✅ **NOT:** Images used without detection verification

---

### 3️⃣ **Images With Zero Detections: EXCLUDED**

**Status: ✅ EXCLUDED FROM HAZARDOUS TRAINING**

If an image has:
- No YOLO inference result → skipped (line 278)
- Zero detections → skipped (line 283)

These images **do not contribute ANY rows** to the hazardous class.

**Risk:** How many merged images will have zero fire/smoke detections? Unknown without full YOLO run.

---

### 4️⃣ **Negative ZIP Images: Always Labeled non_hazardous (Even With False Positives)**

**Code Flow (lines 315-357):**
```python
def build_rows_for_zip_negative_samples(category: str, samples: list[dict], ...):
    for sample in samples:
        # Run YOLO inference
        inference_result = predictor._infer(model, image)
        raw_results = unwrap_prediction_results(inference_result)
        if not raw_results:
            continue  # ← SKIP: No YOLO result
            
        detections: list[Any] = []
        for raw_result in raw_results:
            detections.extend(predictor._result_to_detections(...))
        
        for detection in detections:  # ← ONE ROW PER DETECTION
            feature_row = HazardFeatureExtractor.extract(analysis)
            feature_row.update({
                "hazard_label": "non_hazardous",  # ← ALWAYS non_hazardous
                "dataset_label": detection.class_name,  # whatever YOLO said
                "yolo_class": detection.class_name,
                "yolo_confidence": float(detection.confidence),
            })
            rows.append(feature_row)
```

✅ **CONFIRMED:** Negative images labeled "non_hazardous" regardless of YOLO result
✅ **CONFIRMED:** If YOLO falsely detects fire/smoke in negative image → still labeled non_hazardous
✅ **DATA:** This teaches the classifier to ignore YOLO false positives in negatives

⚠️ **CRITICAL FINDING:** Negative images WITH ZERO detections create **NO ROWS**

---

### 5️⃣ **Expected Hazardous Detection Row Count**

**From Smoke Test Data (50 merged images, no limit):**
```
Input:    50 images from merged dataset (train split)
Output:   157 hazardous rows
Ratio:    157 / 50 = 3.14 detections per image on average
```

**Estimation for Full Dataset (39,047 merged images):**

**Conservative estimate (assuming average 3.0 detections/image):**
```
39,047 images × 3.0 = 117,141 hazardous rows
```

**Optimistic estimate (assuming average 3.5 detections/image):**
```
39,047 images × 3.5 = 136,665 hazardous rows
```

**Realistic range: ~110,000 - 140,000 hazardous rows**

**Uncertainty:** This assumes all merged images have ≥1 detection. If some images have zero detections, actual count will be lower.

---

### 6️⃣ **Expected Non-Hazardous Row Count**

**From Smoke Test Data (100 negative samples across 5 categories):**
```
Input:    100 negative samples from ZIPs
Output:   15 non-hazardous rows
Ratio:    15 / 100 = 15% detection rate
```

**Only images with YOLO detections (even false positives) create rows.**

**Estimation for Full Dataset (2,015 negative samples):**

**Using 15% false positive detection rate:**
```
2,015 samples × 0.15 = ~302 non-hazardous rows
```

**Breakdown by category (scaling from smoke test 10 per category):**
```
cigarette.zip (6,587):      2,015 × (cigarette ratio) × 15% ≈ 150 rows
dust.zip (403):             2,015 × (dust ratio) × 15% ≈ 9 rows
gas_stove.zip (5,216):      2,015 × (gas_stove ratio) × 15% ≈ 120 rows
steam.zip (7,416):          2,015 × (steam ratio) × 15% ≈ 170 rows
welding_1+2 (2,495):        2,015 × (welding ratio) × 15% ≈ 57 rows

Total estimated:            ~450-500 non-hazardous rows (range, not exact)
```

**More conservative estimate: ~300-400 non-hazardous rows**

---

### 7️⃣ **Final Hazardous:Non-Hazardous Ratio**

| Metric | Estimate |
|--------|----------|
| Hazardous rows | 110,000 - 140,000 |
| Non-hazardous rows | 300 - 500 |
| **Ratio** | **220:1 to 465:1** |
| **Non-hazardous %** | **0.2% - 0.5%** |

**Imbalance Level: EXTREME**

This means:
- Dataset is heavily fire/smoke-dominated
- Very few negative examples to anchor the classifier
- Risk of overfitting to hazardous features

---

## CRITICAL ISSUES IDENTIFIED

### ⚠️ **ISSUE #1: Negative Images With Zero Detections Create No Rows**

**Problem:** 
- Smoke test: 100 negative samples → 15 rows (85% completely excluded)
- Most negative ZIP images never see YOLO detections
- These images contribute ZERO training signal

**Impact:**
- Only false positives teach the model
- True negatives (images with correctly zero detections) are wasted
- Classifier trains on edge cases, not representative negatives

**Better approach would be:**
- For negative images: create one row even if zero detections
- Mark those rows with "no_detection" or use image-level features
- Ensures all negative data contributes to non_hazardous class

### ⚠️ **ISSUE #2: Extreme Class Imbalance**

**Current ratio: 220:1 to 465:1 (hazardous:non-hazardous)**

**Impact:**
- Model may learn to always predict "hazardous"
- Non-hazardous class poorly represented
- Training loss dominated by hazardous examples
- Validation metrics may be misleading

**Mitigation needed:**
- Class weights during training
- Downsampling hazardous rows OR
- Upsampling non-hazardous rows OR
- Different loss function for imbalanced data

---

## SUMMARY

### ✅ Code Behavior Confirmed:

1. **One row per detection** - NOT one row per image
2. **Only fire/smoke detections create hazardous rows** - Images are not auto-labeled
3. **Zero-detection images excluded** - Not used for hazardous class
4. **Negative ZIP images always labeled non_hazardous** - Even with false positive fire/smoke detections
5. **CRITICAL:** Negative images with zero detections create **NO ROWS AT ALL**

### 📊 Expected Dataset Composition:

- **Hazardous rows:** 110,000 - 140,000 (YOLO fire/smoke detections only)
- **Non-hazardous rows:** 300 - 500 (mostly false positive detections in negatives)
- **Ratio:** 220:1 to 465:1 (EXTREME IMBALANCE)
- **Non-hazardous %:** Only 0.2% - 0.5% of dataset

### ⚠️ Recommendation:

Before running full extraction, clarify the desired approach:
1. Should negative images with zero detections contribute rows to non_hazardous class?
2. How should class imbalance be handled during training?
3. Is the current non-hazardous sampling strategy appropriate?

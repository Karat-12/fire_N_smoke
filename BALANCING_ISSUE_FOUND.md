# CRITICAL ISSUE FOUND: Class Balancing Causes Split Leakage

## Problem Analysis

### Current Implementation (INCORRECT)
```python
# In main():
feature_rows.extend(rows)  # All splits mixed together

# Then AFTER collecting all data:
balanced_rows, balance_stats = balance_hazard_classes(feature_rows, seed=args.seed)

# balance_hazard_classes() implementation:
def balance_hazard_classes(rows):
    hazardous_rows = [r for r in rows if r.get("hazard_label") == "hazardous"]
    non_hazardous_rows = [r for r in rows if r.get("hazard_label") == "non_hazardous"]
    # ... shuffles and downsamples hazardous rows globally
```

### Issues This Creates

1. **Split Independence Violated** ❌
   - Function receives train + valid + test rows together
   - Downsamples hazardous globally across all splits
   - Result: Train/valid/test may have inconsistent balancing

2. **Validation Metrics Meaningless** ❌
   - If validation set gets artificially balanced during extraction
   - Validation metrics don't reflect real-world distribution
   - False sense of model performance

3. **Evaluation Design Violated** ❌
   - Training should be balanced (2:1 ratio)
   - Validation/test should be UNBALANCED (natural distribution)
   - This ensures model learned to handle class imbalance, not memorized balanced data

4. **Potential Image Leakage** ⚠️
   - Downsampling is random per seed
   - Could theoretically remove same image from one split but keep it in another
   - Though less likely with same seed, violates the principle

---

## Correct Approach

### Split-Aware Balancing
```python
def balance_hazard_classes_per_split(rows, train_only=True, seed=42):
    """Balance classes WITHIN each split, keeping splits completely independent.
    
    Args:
        rows: All rows with 'split' field (train, valid, test)
        train_only: If True, only balance train split. Keep valid/test natural.
        seed: Random seed for reproducibility
    
    Returns:
        (balanced_rows, stats) where each split is independently balanced
    """
    # Group by split
    split_rows = {"train": [], "valid": [], "test": []}
    for row in rows:
        split = row.get("split", "train")
        split_rows[split].append(row)
    
    balanced = []
    stats = {}
    
    for split_name in ("train", "valid", "test"):
        split_data = split_rows[split_name]
        
        # Extract by class within this split only
        split_hazardous = [r for r in split_data if r.get("hazard_label") == "hazardous"]
        split_non_hazardous = [r for r in split_data if r.get("hazard_label") == "non_hazardous"]
        
        if train_only and split_name != "train":
            # For valid/test: keep natural distribution, no balancing
            balanced.extend(split_data)
            stats[split_name] = {
                "original_hazardous": len(split_hazardous),
                "original_non_hazardous": len(split_non_hazardous),
                "final_hazardous": len(split_hazardous),
                "final_non_hazardous": len(split_non_hazardous),
                "note": "No balancing applied to validation/test split",
            }
        else:
            # For train: balance to 2:1
            target_hazardous = min(len(split_hazardous), max(len(split_non_hazardous) * 2, 10))
            rng = random.Random(seed)
            rng.shuffle(split_hazardous)
            balanced_split_hazardous = split_hazardous[:int(target_hazardous)]
            
            split_balanced = split_non_hazardous + balanced_split_hazardous
            rng.shuffle(split_balanced)
            balanced.extend(split_balanced)
            
            stats[split_name] = {
                "original_hazardous": len(split_hazardous),
                "original_non_hazardous": len(split_non_hazardous),
                "final_hazardous": len(balanced_split_hazardous),
                "final_non_hazardous": len(split_non_hazardous),
                "hazardous_removed": len(split_hazardous) - len(balanced_split_hazardous),
            }
    
    # Preserve split information in final rows
    return balanced, stats
```

---

## Key Differences

| Aspect | Current (WRONG) | Fixed (CORRECT) |
|--------|-----------------|-----------------|
| Balancing scope | Entire dataset at once | Each split independently |
| Train balancing | Affects all splits | Only train split balanced |
| Valid/test balance | Artificially balanced | Natural/unbalanced |
| Evaluation quality | Misleading metrics | Meaningful evaluation |
| Split independence | VIOLATED ❌ | PRESERVED ✅ |

---

## What This Means for ML Evaluation

### Training Split (balanced=True)
```
Objective: Learn to classify despite class imbalance
Target: 2:1 hazardous:non-hazardous
Benefit: Prevents model from memorizing majority class
```

### Validation Split (balanced=False)
```
Objective: Monitor real-world performance
Keep: Original distribution (e.g., 50:1 hazardous:non-hazardous)
Benefit: Validates model handles actual imbalance correctly
```

### Test Split (balanced=False)
```
Objective: Final evaluation on realistic data
Keep: Original distribution
Benefit: True measure of production-ready performance
```

---

## Implementation Status

- Current: ❌ BROKEN (global balancing causes leakage)
- Needs: ✅ Split-aware balancing (train only)
- Risk Level: 🔴 CRITICAL (affects model evaluation validity)


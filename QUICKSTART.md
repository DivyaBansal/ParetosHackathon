# Quick Start Guide

Get started with the Task Time Estimator in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Try with Sample Data

Train the model using the included sample data:

```bash
python train.py --data sample_data.csv
```

This will:
- Clean and preprocess 20 sample tasks
- Train both the complexity classifier and time estimator
- Display performance metrics
- Save models to `data/models/`

Expected output:
```
============================================================
TRAINING TIME ESTIMATOR
============================================================
Data cleaning: 20 -> 20 samples
Unique developers: 3
Training samples: 16
Test samples: 4
...
Time Estimator Performance:
  Test Set:
    MAE: X.XX hours
    RMSE: X.XX hours
    R²: X.XX
```

## Step 3: Make Your First Prediction

### Example 1: Basic Prediction

```bash
python predict.py --complexity 5 --developer "john" --estimated-time 8.0
```

### Example 2: With Uncertainty

```bash
python predict.py --complexity 7 --developer "sarah" --estimated-time 12.0 --uncertainty
```

### Example 3: Auto-classify Complexity

```bash
python predict.py --task "Build a user registration system" --developer "mike" --estimated-time 10.0
```

## Step 4: Use Your Own Data

1. Create a CSV file with your historical task data:

```csv
task_complexity,developer,estimated_time,actual_time,task_description
5,alice,8.0,10.5,Implement feature X
3,bob,4.0,3.5,Fix bug in module Y
...
```

2. Place it in `data/raw/` directory:

```bash
mkdir -p data/raw
cp your_data.csv data/raw/
```

3. Train with your data:

```bash
python train.py --data data/raw/your_data.csv
```

## Common Use Cases

### Case 1: You have task complexity already

```bash
python predict.py --complexity 6 --developer "alice" --estimated-time 10.0
```

### Case 2: You want to classify complexity from description

```bash
python predict.py --task "Refactor authentication system" --developer "alice" --estimated-time 10.0
```

### Case 3: You want prediction ranges

```bash
python predict.py --complexity 6 --developer "alice" --estimated-time 10.0 --uncertainty
```

Output:
```
Predicted Actual Time: 12.45 hours
95% Confidence Interval: [9.96, 14.94] hours
```

## Tips for Better Results

1. **Training Data Size**: Use at least 100+ samples for reasonable accuracy. 2000+ is ideal.

2. **Data Quality**: Ensure:
   - Consistent developer names (case-sensitive)
   - Realistic time estimates
   - Accurate actual times
   - Valid complexity ranges (1-10)

3. **Developer Consistency**: Use the same developer names during training and prediction:
   - Good: "john", "john", "john"
   - Bad: "john", "John", "john smith"

4. **Outlier Handling**: The system automatically removes extreme outliers, but manual data cleaning helps.

## What's Next?

- Read the full [README.md](README.md) for detailed documentation
- Explore [src/config.py](src/config.py) to customize model parameters
- Check model performance after training
- Integrate predictions into your workflow

## Troubleshooting

### "Required model files not found"
→ Run `python train.py --data <your_data.csv>` first

### "Missing required columns"
→ Check your CSV has: `task_complexity`, `developer`, `estimated_time`, `actual_time`

### Poor predictions
→ Need more training data or better data quality

## Need Help?

Refer to:
1. [README.md](README.md) - Full documentation
2. Sample data format in [sample_data.csv](sample_data.csv)
3. Code comments in `src/` modules

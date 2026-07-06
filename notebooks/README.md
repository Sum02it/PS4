# RRM-Plus Simulator: Notebooks Documentation

This directory contains Jupyter notebooks for demonstrating and analyzing the RRM-Plus Simulator system.

## Notebooks Overview

### 1. `01_Simulation_Demo.ipynb`
**Purpose**: Interactive demonstration of the RRM-Plus Simulator

**Contents**:
- Simulator setup and configuration
- Running short simulations
- Visualizing network behavior
- Demonstrating key features:
  - Access Point (AP) telemetry collection
  - Client measurements and performance metrics
  - Interference detection and classification
  - Additional radio sensing capabilities
  - Multi-Armed Bandit (MAB) channel selection

**Key Features Demonstrated**:
- Real-time network simulation
- Telemetry data collection
- Spectral feature extraction
- Interference source modeling (BLE, Zigbee, Microwave)
- Channel utilization monitoring
- Client throughput and PER tracking

**Usage**:
```python
# Run all cells to see:
# 1. Simulator initialization
# 2. Simulation execution
# 3. Data visualization
# 4. Performance metrics
```

**Outputs**:
- Telemetry CSV files
- Network performance visualizations
- AP and client statistics
- Interference detection results

---

### 2. `02_Analysis.ipynb`
**Purpose**: Comprehensive analysis of 24-hour telemetry data and system performance

**Contents**:

#### Section 1: 24-Hour Telemetry Analysis
- Dataset statistics and coverage
- Diurnal patterns (client count variations over 24 hours)
- Channel utilization trends
- Non-WiFi interference detection patterns
- Channel distribution analysis

**Key Metrics**:
- Total telemetry rows: ~275,000
- AP telemetry entries: ~35,880
- Client measurements: ~239,200
- Full 24-hour coverage (0-24 hours)

#### Section 2: Classifier Performance Analysis
- WiFi/Non-WiFi classification results
- Prediction confidence distribution
- Class distribution over time
- Classifier accuracy metrics

**Key Metrics**:
- Total predictions: ~35,880
- Class distribution: Non-WiFi (64.8%), WiFi (35.2%)
- Mean confidence: 0.673
- Confidence range: 0.500 - 0.981

#### Section 3: Operational Plan Decisions Analysis
- Change request decisions
- Guardrail effectiveness
- Decision distribution by type
- Decisions over time (hourly patterns)
- AP activity patterns
- Channel change targets

**Key Metrics**:
- Total decisions: ~71
- Decision breakdown: REJECT (100%) - demonstrating guardrails working
- All decisions properly validated before execution

#### Section 4: Rollback Analysis
- Automatic rollback triggers
- Rollback patterns over time
- Trigger type distribution
- System safety metrics

**Key Metrics**:
- Total rollbacks: ~147
- Primary trigger: INTERFERENCE_EVENT (100%)
- Demonstrates automatic safety mechanisms

**Usage**:
```python
# Prerequisites:
# 1. Generate 24-hour log: python scripts/generate_24h_fast.py
# 2. Generate predictions: python scripts/test_classifier.py
# 3. Run operational plan replay: python scripts/replay_operational_plan.py

# Then run all cells in this notebook to:
# 1. Load and analyze telemetry data
# 2. Evaluate classifier performance
# 3. Analyze operational plan decisions
# 4. Examine rollback patterns
```

**Outputs**:
- `visualizations/24hour_telemetry_analysis.png` - Diurnal patterns and channel usage
- `visualizations/classifier_analysis.png` - Classification results
- `visualizations/operational_plan_decisions.png` - Decision analysis
- `visualizations/rollback_analysis.png` - Rollback patterns

---

## Data Requirements

### For `01_Simulation_Demo.ipynb`:
- No prerequisites - generates its own data
- Creates telemetry files in `data/` directory

### For `02_Analysis.ipynb`:
Required data files (must be generated first):
1. `data/telemetry_24hour.csv` - 24-hour telemetry log
   - Generate with: `python scripts/generate_24h_fast.py`
   - Takes ~15-20 minutes
   - Produces ~275,000 rows

2. `data/telemetry_with_predictions.csv` - Classifier predictions
   - Generate with: `python scripts/test_classifier.py`
   - Requires trained classifier model
   - Adds prediction columns to telemetry

3. `data/operational_plan_decisions.csv` - Change decisions
   - Generate with: `python scripts/replay_operational_plan.py`
   - Contains all change request decisions

4. `data/operational_plan_rollbacks.csv` - Rollback events
   - Generated with: `python scripts/replay_operational_plan.py`
   - Contains automatic rollback triggers

---

## Dependencies

Both notebooks require:
```python
pandas >= 1.3.0
numpy >= 1.21.0
matplotlib >= 3.4.0
seaborn >= 0.11.0
jupyter >= 1.0.0
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn jupyter
```

---

## Running the Notebooks

### Option 1: Jupyter Notebook
```bash
# Start Jupyter server
jupyter notebook

# Navigate to notebooks/ directory
# Open desired notebook
# Run all cells: Cell -> Run All
```

### Option 2: JupyterLab
```bash
# Start JupyterLab
jupyter lab

# Open notebook from file browser
# Run all cells: Run -> Run All Cells
```

### Option 3: Command Line Execution
```bash
# Execute notebook and save outputs
jupyter nbconvert --to notebook --execute notebooks/02_Analysis.ipynb --output 02_Analysis_executed.ipynb
```

### Option 4: Python Script Alternative
For `02_Analysis.ipynb`, you can also use the equivalent Python script:
```bash
python scripts/analysis_submission.py
```

---

## Notebook Structure

### `01_Simulation_Demo.ipynb` Structure:
1. **Setup & Imports** - Load dependencies and configure environment
2. **Simulator Configuration** - Set simulation parameters
3. **Run Simulation** - Execute simulator and collect data
4. **Data Analysis** - Analyze telemetry and metrics
5. **Visualization** - Create plots and charts
6. **Results Summary** - Display key findings

### `02_Analysis.ipynb` Structure:
1. **Setup & Imports** - Load dependencies
2. **24-Hour Telemetry Analysis** - Comprehensive data analysis
3. **Classifier Performance Analysis** - ML model evaluation
4. **Operational Plan Decisions Analysis** - Guardrail effectiveness
5. **Rollback Analysis** - Safety mechanism evaluation
6. **Summary** - Key findings and conclusions

---

## Key Insights from Analysis

### Diurnal Patterns
- **Night (0-6am)**: Low client count (~9 clients/AP)
- **Morning Rise (6-9am)**: Gradual increase to ~15 clients/AP
- **Peak Hours (9am-5pm)**: High activity (~32-34 clients/AP)
- **Evening (5-8pm)**: Moderate activity (~32 clients/AP)
- **Night Decline (8pm-12am)**: Decreasing to ~18-19 clients/AP

### Classifier Performance
- **High Confidence**: Mean 0.673, indicating reliable predictions
- **Class Balance**: 64.8% Non-WiFi, 35.2% WiFi
- **Temporal Patterns**: Class distribution varies by hour

### Operational Plan Effectiveness
- **100% Rejection Rate**: All change requests rejected due to guardrails
- **Safety First**: System prioritizes stability over optimization
- **Validation Pipeline**: All checks passed before decisions

### Rollback System
- **147 Rollbacks**: Automatic safety triggers activated
- **Primary Cause**: Interference events detected
- **Rapid Response**: System automatically reverts unsafe changes

---

## Troubleshooting

### Common Issues

1. **Import Errors**
   - Ensure you're running from project root directory
   - Check that `sys.path.insert(0, str(Path().absolute().parent))` is correct
   - Verify all dependencies are installed

2. **Missing Data Files**
   - Run prerequisite scripts to generate data
   - Check file paths are correct (relative to notebook location)
   - Ensure data files exist in `data/` directory

3. **Visualization Errors**
   - Check matplotlib backend (use 'Agg' for non-interactive)
   - Verify `visualizations/` directory exists
   - Ensure sufficient disk space for image files

4. **Memory Issues**
   - 24-hour log is large (~275K rows)
   - Consider using chunked processing for very large datasets
   - Close unused plots to free memory

---

## Output Files

### Generated by Notebooks:

**From `01_Simulation_Demo.ipynb`**:
- `data/telemetry.csv` - Simulation telemetry
- Various visualization files

**From `02_Analysis.ipynb`**:
- `visualizations/24hour_telemetry_analysis.png`
- `visualizations/classifier_analysis.png`
- `visualizations/operational_plan_decisions.png`
- `visualizations/rollback_analysis.png`

---

## Additional Resources

- **Main Project README**: `README.md` (project root)
- **Technical Report**: `TECHNICAL_REPORT.md`
- **Project Documentation**: `PROJECT_DOCUMENTATION.md`
- **Scripts Documentation**: `scripts/README.md`

---

## Authors

RRM-Plus Team - Inter IIT Mid-Term Submission

## License

See main project LICENSE file.

---

## Quick Start Guide

### First Time Setup:
```bash
# 1. Install dependencies
pip install pandas numpy matplotlib seaborn jupyter

# 2. Generate required data (for analysis notebook)
python scripts/generate_24h_fast.py          # ~20 min
python scripts/train_classifier.py          # ~2 min
python scripts/test_classifier.py           # ~1 min
python scripts/replay_operational_plan.py    # ~5 min

# 3. Open notebook
jupyter notebook notebooks/02_Analysis.ipynb

# 4. Run all cells
```

### Quick Demo:
```bash
# Just want to see the simulator in action?
jupyter notebook notebooks/01_Simulation_Demo.ipynb
# Run all cells - no prerequisites needed!
```

---

**Last Updated**: 2024
**Version**: 1.0




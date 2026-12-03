# 💧 Water Quality Analyzer

### Comprehensive Water Quality Assessment and Analysis Using Python

## 📌 Project Overview

Water Quality Analyzer is a Python-based data analysis project designed to explore, analyze, and visualize water quality data using physical and chemical parameters.

The project integrates water quality datasets and provides an interactive dashboard to examine water quality observations, identify missing values, analyze parameter relationships, and compare monitoring stations.

The dashboard helps users understand water quality data through interactive visualizations and structured analysis.

## 🎯 Objectives

- Integrate physical and chemical water quality datasets.
- Perform data inspection and preprocessing.
- Identify and analyze missing values.
- Explore important water quality parameters.
- Analyze correlations between parameters.
- Compare water quality observations across monitoring stations.
- Present analytical results through an interactive dashboard.

## ✨ Key Features

- **Interactive Dashboard:** Explore water quality data through a user-friendly interface.
- **Dataset Overview:** View records, parameters, and dataset information.
- **Parameter Analysis:** Examine individual physical and chemical parameters.
- **Station Analysis:** Compare observations across monitoring stations.
- **Missing Value Analysis:** Identify missing data in datasets.
- **Correlation Analysis:** Visualize relationships between numerical parameters.
- **Dataset Explorer:** Browse and download available datasets.
- **WQI Module:** Included as a planned extension; WQI calculation is not currently enabled in the dashboard.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Streamlit | Interactive dashboard |
| Plotly | Data visualization |
| CSV | Dataset storage |
| Git & GitHub | Version control and project hosting |

## 📂 Project Structure

```text
Water-Quality-Analyzer/
│
├── app.py
├── water_analyzer_app.py
├── *.py
├── *.csv
│
├── core_wqi_results/
├── wqi_validation_results/
├── wqi_standards_sensitivity_results/
│
└── README.md
```

*The repository also contains supporting scripts, datasets, and generated analysis results.*

## ⚙️ Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/simransandhu15/Water-Quality-Analyzer.git
```

### 2. Open the Project Folder

```bash
cd Water-Quality-Analyzer
```

### 3. Install Required Libraries

```bash
pip install pandas numpy streamlit plotly
```

### 4. Run the Dashboard

```bash
python -m streamlit run app.py
```

The dashboard will open in your default web browser.

## 📊 Analysis Modules

1. Overview
2. Parameter Analysis
3. Station Analysis
4. Missing Value Analysis
5. Dataset Explorer
6. Correlation Analysis
7. WQI Module (planned)

## 🚀 Future Scope

- Implementation of a complete Water Quality Index (WQI) calculation module.
- Water quality classification based on applicable standards.
- Machine learning-based water quality prediction.
- Integration of real-time water quality monitoring data.
- Extended geographical and temporal analysis.

## 🎓 Project Information

**Project Title:** Water Quality Analyzer

**Domain:** Data Science and Python

**Academic Program:** Master of Computer Applications (MCA)

**Academic Session:** 2026–2027

## 👩‍💻 Author

**Simran Sandhu**

---

*This project is developed for academic and learning purposes. The current dashboard provides data analysis and visualization; it does not independently certify water as safe or unsafe for drinking.*

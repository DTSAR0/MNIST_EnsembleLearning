# MNIST Ensemble Learning - Decision Tree Classifier

A machine learning project that implements a Decision Tree classifier from scratch to recognize handwritten digits (0-9) from the MNIST dataset using Gini impurity for splitting criteria.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Algorithm Details](#algorithm-details)
- [Results](#results)
- [Requirements](#requirements)

## 🎯 Overview

This project implements a complete Decision Tree classifier for the MNIST handwritten digit recognition task. The classifier:

- Finds optimal thresholds for all 784 pixels (28×28 images)
- Uses Gini impurity as the splitting criterion
- Builds a recursive decision tree up to depth 5
- Makes predictions on test data
- Evaluates performance using accuracy and confusion matrix

## ✨ Features

- **Custom Decision Tree Implementation**: Built from scratch without using sklearn's DecisionTreeClassifier
- **Gini Impurity**: Uses Gini gain for optimal feature selection
- **Recursive Tree Building**: Constructs tree up to configurable max depth (default: 5)
- **Pixel-level Analysis**: Analyzes all 784 pixels to find best splitting thresholds
- **Comprehensive Evaluation**: 
  - Overall accuracy
  - Per-class accuracy
  - Confusion matrix visualization
- **Dual Testing**: 
  - Tests on train/test split from training data
  - Tests on separate `mnist_test.csv` file

## 📁 Project Structure

```
MNIST_EnsembleLearning/
├── MNIST_EnsembleLearning.py    # Main implementation file
├── mnist_train_small.csv         # Training dataset (20,000 samples)
├── mnist_test.csv                # Test dataset (10,000 samples)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── confusion_matrix.png          # Generated confusion matrix visualization
```

## 🚀 Installation

1. **Clone or download the repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Or install manually:
   ```bash
   pip install pandas numpy matplotlib seaborn tensorflow keras scikit-learn
   ```

## 💻 Usage

### Basic Usage

Simply run the main script:

```bash
python3 MNIST_EnsembleLearning.py
```

### What the Script Does

1. **Step 1**: Loads and preprocesses MNIST training data
2. **Step 2**: Finds best thresholds for all 784 pixels using Gini impurity
3. **Step 3**: Recursively builds decision tree to depth 5
4. **Step 4**: Makes predictions on test set and evaluates performance
5. **Step 5**: Tests on `mnist_test.csv` and outputs results

### Output

The script provides:

- **Threshold Analysis**: Best threshold and Gini gain for each pixel
- **Class Distribution**: Number of samples per class (0-9)
- **Tree Building Progress**: Shows splits at each depth level
- **Accuracy Metrics**: Overall and per-class accuracy
- **Confusion Matrix**: Both text and visual representation
- **Test Results**: Performance on `mnist_test.csv`

## 🔬 Algorithm Details

### Decision Tree Building Process

1. **Threshold Finding**: For each pixel (feature), the algorithm:
   - Tests thresholds between consecutive unique values
   - Calculates Gini gain for each split
   - Selects threshold with maximum Gini gain

2. **Tree Construction**:
   - Starts at root node
   - Finds best pixel and threshold for splitting
   - Recursively builds left and right subtrees
   - Stops when:
     - Maximum depth reached
     - Too few samples for splitting
     - No good split found

3. **Gini Impurity**:
   - Measures class distribution impurity
   - Formula: `Gini = 1 - Σ(p_i²)`
   - Lower Gini = purer split
   - Gini Gain = reduction in impurity after split

4. **Prediction**:
   - Traverses tree from root to leaf
   - At each split node: checks pixel value against threshold
   - Returns class from leaf node

### Key Methods

- `gini_impurity(y)`: Calculates Gini impurity for class distribution
- `gini_gain(y, y_left, y_right)`: Calculates Gini gain from split
- `find_best_threshold(X_feature, y)`: Finds optimal threshold for a feature
- `find_best_thresholds_for_all_pixels(X, y)`: Analyzes all pixels
- `build_tree_recursive(X, y, depth, node_name)`: Recursively builds tree
- `predict_one(tree, x)`: Predicts class for single image
- `predict(tree, X)`: Predicts classes for entire dataset

## 📊 Results

The model outputs:

- **Accuracy**: Overall classification accuracy
- **Per-Class Accuracy**: Performance for each digit (0-9)
- **Confusion Matrix**: Shows which digits are confused with each other
- **Visualization**: Heatmap of confusion matrix saved as PNG

### Example Output Structure

```
STEP 1: Finding best thresholds for all pixels
- Analyzes 784 pixels
- Shows best threshold and Gini gain

STEP 2: Recursive tree building to depth 5
- Shows splits at each level
- Displays best pixel and threshold for each node

STEP 3: Prediction on test set
- Accuracy: X.XXXX (XX.XX%)
- Confusion matrix
- Per-class statistics

TESTING ON mnist_test.csv
- Loads external test file
- Makes predictions
- Outputs results
```

## 📦 Requirements

- Python 3.7+
- pandas >= 1.5.0
- numpy >= 1.23.0
- matplotlib >= 3.6.0
- seaborn >= 0.12.0
- tensorflow >= 2.10.0
- keras >= 2.10.0
- scikit-learn >= 1.0.0

## 🎓 Educational Value

This project demonstrates:

- **Decision Tree Fundamentals**: Understanding how decision trees work
- **Gini Impurity**: Alternative to entropy for splitting criteria
- **Recursive Algorithms**: Tree construction using recursion
- **Feature Selection**: Finding optimal thresholds for continuous features
- **Model Evaluation**: Accuracy, confusion matrix, and per-class metrics
- **Data Preprocessing**: Handling MNIST image data format

## 📝 Notes

- The implementation uses Gini impurity instead of information gain (entropy)
- Tree depth is limited to 5 levels to prevent overfitting
- Minimum samples per split: 2 (configurable)
- All 784 pixels are analyzed, but only the best ones are used for splits

## 🔧 Configuration

You can modify these parameters in the code:

```python
dt = DecisionTree(min_samples_split=2, max_depth=5)
```

- `min_samples_split`: Minimum samples required to split a node
- `max_depth`: Maximum depth of the tree

## 📄 License

This project is for educational purposes.

## 👤 Author

Dmytro Tsariuk
dimatsaryuk30@gmail.com

---

**Note**: This is a learning project implementing Decision Trees from scratch. For production use, consider using optimized libraries like scikit-learn.

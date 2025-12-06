#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import keras
import keras.layers as layers
import keras.models as models
import keras.utils as utils
import keras.optimizers as optimizers
import keras.losses as losses
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

class Node():
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, gain_info=None, value=None):

        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.gain_info = gain_info

        self.value = value

class DecisionTree():
    def __init__(self, min_samples_split=2, max_depth=5):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.root = None
    
    def gini_impurity(self, y):
        """Calculate Gini impurity of target values"""
        if len(y) == 0:
            return 0
        counts = np.bincount(y)
        probabilities = counts / len(y)
        return 1 - np.sum(probabilities ** 2)
    
    def gini_gain(self, y, y_left, y_right):
        """Calculate Gini gain from a split (reduction in Gini impurity)"""
        if len(y_left) == 0 or len(y_right) == 0:
            return 0
        parent_gini = self.gini_impurity(y)
        left_weight = len(y_left) / len(y)
        right_weight = len(y_right) / len(y)
        child_gini = left_weight * self.gini_impurity(y_left) + right_weight * self.gini_impurity(y_right)
        return parent_gini - child_gini
    
    def find_best_threshold(self, X_feature, y):
        """Find the best threshold for a single feature"""
        best_threshold = None
        best_gini = -1
        
        # Get unique values and sort them
        unique_values = np.unique(X_feature)
        
        # If all values are the same, return mean as threshold with 0 gini gain
        if len(unique_values) <= 1:
            return np.mean(X_feature) if len(X_feature) > 0 else 0, 0
        
        # Try thresholds between consecutive values
        for i in range(len(unique_values) - 1):
            threshold = (unique_values[i] + unique_values[i + 1]) / 2
            
            # Split data
            left_mask = X_feature <= threshold
            right_mask = X_feature > threshold
            
            y_left = y[left_mask]
            y_right = y[right_mask]
            
            # Skip if split doesn't meet minimum samples requirement
            if len(y_left) < self.min_samples_split or len(y_right) < self.min_samples_split:
                continue
            
            # Calculate Gini gain
            gini = self.gini_gain(y, y_left, y_right)
            
            if gini > best_gini:
                best_gini = gini
                best_threshold = threshold
        
        # If no valid threshold found, use mean value with 0 gini gain
        if best_threshold is None:
            best_threshold = np.mean(X_feature)
            best_gini = 0
        
        return best_threshold, best_gini
    
    def find_best_thresholds_for_all_pixels(self, X, y):
        """Find best threshold for every pixel (feature) and print results"""
        # Convert to numpy arrays if needed
        if hasattr(y, 'values'):
            y = y.values
        y = np.array(y).astype(int)
        
        num_features = X.shape[1]
        best_thresholds = []
        best_ginis = []
        
        print(f"\nFinding best thresholds for {num_features} pixels using Gini impurity...")
        print("-" * 80)
        
        for feature_idx in range(num_features):
            X_feature = X.iloc[:, feature_idx].values if hasattr(X, 'iloc') else X[:, feature_idx]
            X_feature = np.array(X_feature)
            
            threshold, gini = self.find_best_threshold(X_feature, y)
            
            best_thresholds.append(threshold)
            best_ginis.append(gini)
            
            # Print every 50 pixels to avoid too much output
            if (feature_idx + 1) % 50 == 0 or feature_idx == 0:
                threshold_str = f"{threshold:8.2f}" if threshold is not None else "    None"
                print(f"Pixel {feature_idx + 1:3d}: Best Threshold = {threshold_str}, Gini Gain = {gini:.6f}")
        
        print("-" * 80)
        print(f"\nSummary:")
        print(f"Total pixels analyzed: {num_features}")
        
        # Print class distribution (0-9)
        unique_classes, class_counts = np.unique(y, return_counts=True)
        class_dict = dict(zip(unique_classes, class_counts))
        print(f"\nClass distribution (0-9):")
        for class_label in range(10):
            count = class_dict.get(class_label, 0)
            percentage = (count / len(y)) * 100
            print(f"  Class {class_label}: {count:5d} samples ({percentage:5.2f}%)")
        
        # Filter out negative gini gains (which indicate no valid split found)
        valid_ginis = [g for g in best_ginis if g >= 0]
        if valid_ginis:
            max_gini_idx = np.argmax(best_ginis)
            max_gini_pixel = max_gini_idx + 1
            max_gini_threshold = best_thresholds[max_gini_idx]
            print(f"\nAverage Gini gain: {np.mean(valid_ginis):.6f}")
            print(f"Max Gini gain: {np.max(valid_ginis):.6f} (at pixel {max_gini_pixel})")
            print(f"Threshold for pixel {max_gini_pixel}: {max_gini_threshold:.2f}")
            print(f"Min Gini gain: {np.min(valid_ginis):.6f}")
        else:
            print("No valid splits found for any pixel")
        
        return best_thresholds, best_ginis
    
    def split_and_find_new_thresholds(self, X, y, split_pixel_idx, split_threshold):
        """
        Splits the tree into two nodes by the first threshold and searches for new thresholds
        in the split parts
        
        Args:
            X: pixel data
            y: class labels
            split_pixel_idx: pixel index for splitting (0-based, i.e., 409 for pixel 410)
            split_threshold: threshold for splitting
        """
        # Convert to numpy arrays if needed
        if hasattr(y, 'values'):
            y = y.values
        y = np.array(y).astype(int)
        
        # Get pixel value for splitting
        if hasattr(X, 'iloc'):
            split_feature = X.iloc[:, split_pixel_idx].values
        else:
            split_feature = X[:, split_pixel_idx]
        split_feature = np.array(split_feature)
        
        # Split data into two parts
        left_mask = split_feature <= split_threshold
        right_mask = split_feature > split_threshold
        
        if hasattr(X, 'iloc'):
            X_left = X.iloc[left_mask]
            X_right = X.iloc[right_mask]
        else:
            X_left = X[left_mask]
            X_right = X[right_mask]
        
        y_left = y[left_mask]
        y_right = y[right_mask]
        
        print(f"\n{'='*80}")
        print(f"Splitting by Pixel {split_pixel_idx + 1} with threshold {split_threshold:.2f}")
        print(f"{'='*80}")
        print(f"Left node (<= {split_threshold:.2f}): {len(y_left)} samples")
        print(f"Right node (> {split_threshold:.2f}): {len(y_right)} samples")
        
        # Find best thresholds for left part
        print(f"\n{'─'*80}")
        print("Searching for best thresholds for LEFT node:")
        print(f"{'─'*80}")
        left_thresholds = []
        left_ginis = []
        
        for feature_idx in range(X.shape[1]):
            if hasattr(X_left, 'iloc'):
                X_feature = X_left.iloc[:, feature_idx].values
            else:
                X_feature = X_left[:, feature_idx]
            X_feature = np.array(X_feature)
            
            threshold, gini = self.find_best_threshold(X_feature, y_left)
            left_thresholds.append(threshold)
            left_ginis.append(gini)
            
            if (feature_idx + 1) % 100 == 0 or feature_idx == 0:
                threshold_str = f"{threshold:8.2f}" if threshold is not None else "    None"
                print(f"Pixel {feature_idx + 1:3d}: Threshold = {threshold_str}, Gini Gain = {gini:.6f}")
        
        # Find best thresholds for right part
        print(f"\n{'─'*80}")
        print("Searching for best thresholds for RIGHT node:")
        print(f"{'─'*80}")
        right_thresholds = []
        right_ginis = []
        
        for feature_idx in range(X.shape[1]):
            if hasattr(X_right, 'iloc'):
                X_feature = X_right.iloc[:, feature_idx].values
            else:
                X_feature = X_right[:, feature_idx]
            X_feature = np.array(X_feature)
            
            threshold, gini = self.find_best_threshold(X_feature, y_right)
            right_thresholds.append(threshold)
            right_ginis.append(gini)
            
            if (feature_idx + 1) % 100 == 0 or feature_idx == 0:
                threshold_str = f"{threshold:8.2f}" if threshold is not None else "    None"
                print(f"Pixel {feature_idx + 1:3d}: Threshold = {threshold_str}, Gini Gain = {gini:.6f}")
        
        # Compare results
        print(f"\n{'='*80}")
        print("RESULTS COMPARISON:")
        print(f"{'='*80}")
        
        # Left node
        valid_left_ginis = [g for g in left_ginis if g >= 0]
        if valid_left_ginis:
            max_left_idx = np.argmax(left_ginis)
            max_left_pixel = max_left_idx + 1
            max_left_threshold = left_thresholds[max_left_idx]
            max_left_gini = np.max(valid_left_ginis)
            
            print(f"\nLEFT NODE (<= {split_threshold:.2f}):")
            print(f"  Best Gini gain: {max_left_gini:.6f}")
            print(f"  Best pixel: {max_left_pixel}")
            print(f"  Threshold for pixel {max_left_pixel}: {max_left_threshold:.2f}")
            print(f"  Average Gini gain: {np.mean(valid_left_ginis):.6f}")
        else:
            print(f"\nLEFT NODE: No valid splits")
            max_left_gini = 0
        
        # Right node
        valid_right_ginis = [g for g in right_ginis if g >= 0]
        if valid_right_ginis:
            max_right_idx = np.argmax(right_ginis)
            max_right_pixel = max_right_idx + 1
            max_right_threshold = right_thresholds[max_right_idx]
            max_right_gini = np.max(valid_right_ginis)
            
            print(f"\nRIGHT NODE (> {split_threshold:.2f}):")
            print(f"  Best Gini gain: {max_right_gini:.6f}")
            print(f"  Best pixel: {max_right_pixel}")
            print(f"  Threshold for pixel {max_right_pixel}: {max_right_threshold:.2f}")
            print(f"  Average Gini gain: {np.mean(valid_right_ginis):.6f}")
        else:
            print(f"\nRIGHT NODE: No valid splits")
            max_right_gini = 0
        
        # Overall comparison
        print(f"\n{'─'*80}")
        print("OVERALL COMPARISON:")
        print(f"{'─'*80}")
        print(f"Left node - best Gini: {max_left_gini:.6f}")
        print(f"Right node - best Gini: {max_right_gini:.6f}")
        
        if max_left_gini > max_right_gini:
            print(f"✓ Left node has better Gini gain")
        elif max_right_gini > max_left_gini:
            print(f"✓ Right node has better Gini gain")
        else:
            print(f"Both nodes have the same Gini gain")
        
        return {
            'left': {
                'thresholds': left_thresholds,
                'ginis': left_ginis,
                'X': X_left,
                'y': y_left
            },
            'right': {
                'thresholds': right_thresholds,
                'ginis': right_ginis,
                'X': X_right,
                'y': y_right
            }
        }
    
    def build_tree_recursive(self, X, y, depth=0, node_name="Root"):
        """
        Recursively builds decision tree up to max_depth
        
        Args:
            X: pixel data
            y: class labels
            depth: current tree depth
            node_name: node name for output
        """
        # Convert to numpy arrays if needed
        if hasattr(y, 'values'):
            y = y.values
        y = np.array(y).astype(int)
        
        # Check stopping conditions
        if depth >= self.max_depth:
            # Reached maximum depth - leaf node
            most_common_class = np.bincount(y).argmax() if len(y) > 0 else 0
            print(f"\n{'  '*depth}[{node_name}] Depth {depth}: LEAF NODE")
            print(f"{'  '*depth}  Most common class: {most_common_class}, Samples: {len(y)}")
            return {
                'type': 'leaf',
                'class': most_common_class,
                'samples': len(y),
                'depth': depth
            }
        
        if len(y) < self.min_samples_split * 2:
            # Too few samples for splitting - leaf node
            most_common_class = np.bincount(y).argmax() if len(y) > 0 else 0
            print(f"\n{'  '*depth}[{node_name}] Depth {depth}: LEAF NODE (too few samples)")
            print(f"{'  '*depth}  Most common class: {most_common_class}, Samples: {len(y)}")
            return {
                'type': 'leaf',
                'class': most_common_class,
                'samples': len(y),
                'depth': depth
            }
        
        # Find best threshold for all pixels
        num_features = X.shape[1]
        best_thresholds = []
        best_ginis = []
        
        for feature_idx in range(num_features):
            if hasattr(X, 'iloc'):
                X_feature = X.iloc[:, feature_idx].values
            else:
                X_feature = X[:, feature_idx]
            X_feature = np.array(X_feature)
            
            threshold, gini = self.find_best_threshold(X_feature, y)
            best_thresholds.append(threshold)
            best_ginis.append(gini)
        
        # Find best pixel for splitting
        valid_ginis = [g for g in best_ginis if g >= 0]
        if not valid_ginis or max(valid_ginis) <= 0:
            # No good split - leaf node
            most_common_class = np.bincount(y).argmax() if len(y) > 0 else 0
            print(f"\n{'  '*depth}[{node_name}] Depth {depth}: LEAF NODE (no good split)")
            print(f"{'  '*depth}  Most common class: {most_common_class}, Samples: {len(y)}")
            return {
                'type': 'leaf',
                'class': most_common_class,
                'samples': len(y),
                'depth': depth
            }
        
        max_gini_idx = np.argmax(best_ginis)
        max_gini_pixel = max_gini_idx + 1
        max_gini_threshold = best_thresholds[max_gini_idx]
        max_gini = best_ginis[max_gini_idx]
        
        # Print information about current node
        print(f"\n{'='*80}")
        print(f"{'  '*depth}[{node_name}] Depth {depth}: SPLIT")
        print(f"{'='*80}")
        print(f"{'  '*depth}Best pixel: {max_gini_pixel}")
        print(f"{'  '*depth}Threshold: {max_gini_threshold:.2f}")
        print(f"{'  '*depth}Gini gain: {max_gini:.6f}")
        print(f"{'  '*depth}Total number of samples: {len(y)}")
        
        # Split data
        if hasattr(X, 'iloc'):
            split_feature = X.iloc[:, max_gini_idx].values
        else:
            split_feature = X[:, max_gini_idx]
        split_feature = np.array(split_feature)
        
        left_mask = split_feature <= max_gini_threshold
        right_mask = split_feature > max_gini_threshold
        
        if hasattr(X, 'iloc'):
            X_left = X.iloc[left_mask]
            X_right = X.iloc[right_mask]
        else:
            X_left = X[left_mask]
            X_right = X[right_mask]
        
        y_left = y[left_mask]
        y_right = y[right_mask]
        
        print(f"{'  '*depth}Left node (<= {max_gini_threshold:.2f}): {len(y_left)} samples")
        print(f"{'  '*depth}Right node (> {max_gini_threshold:.2f}): {len(y_right)} samples")
        
        # Recursively build left and right nodes
        left_node = self.build_tree_recursive(X_left, y_left, depth + 1, f"{node_name}->Left")
        right_node = self.build_tree_recursive(X_right, y_right, depth + 1, f"{node_name}->Right")
        
        return {
            'type': 'split',
            'pixel': max_gini_pixel,
            'threshold': max_gini_threshold,
            'gini_gain': max_gini,
            'depth': depth,
            'samples': len(y),
            'left': left_node,
            'right': right_node
        }
    
    def predict_one(self, tree, x):
        """
        Predicts class for one image by traversing the tree
        
        Args:
            tree: decision tree (dictionary)
            x: one image (row with 784 pixels)
        
        Returns:
            predicted_class: predicted class (0-9)
        """
        # If this is a leaf node, return the class
        if tree['type'] == 'leaf':
            return tree['class']
        
        # If this is a split node, check threshold
        pixel_idx = tree['pixel'] - 1  # Convert from 1-based to 0-based
        threshold = tree['threshold']
        
        # Get pixel value
        if hasattr(x, 'iloc'):
            pixel_value = x.iloc[pixel_idx]
        elif hasattr(x, 'values'):
            pixel_value = x.values[pixel_idx]
        else:
            pixel_value = x[pixel_idx]
        
        # Choose left or right node
        if pixel_value <= threshold:
            return self.predict_one(tree['left'], x)
        else:
            return self.predict_one(tree['right'], x)
    
    def predict(self, tree, X):
        """
        Predicts classes for the entire test set
        
        Args:
            tree: decision tree (dictionary)
            X: test dataset (DataFrame or numpy array)
        
        Returns:
            predictions: array of predicted classes
        """
        predictions = []
        
        for i in range(len(X)):
            if hasattr(X, 'iloc'):
                x = X.iloc[i]
            else:
                x = X[i]
            pred = self.predict_one(tree, x)
            predictions.append(pred)
        
        return np.array(predictions)

def split_data(data_frame):
    df_train,df_test = train_test_split (data_frame, test_size=0.3, random_state=50, shuffle = True)
    X_train = df_train.iloc[:,1:785]
    y_train = df_train.iloc[:,0]
    X_test = df_test.iloc[:,1:785]
    y_test = df_test.iloc[:,0]
    print("X_train.shape: ", X_train.shape, "y_train.shape: ", y_train.shape, "X_test.shape: ", X_test.shape, "y_test.shape: ", y_test.shape)
    return X_train, y_train, X_test, y_test

def show_image(data_frame):
    for i in range(8):
        # define subplot
        plt.subplot(240+1+i)
        # plot raw pixel data
        ith_image = data_frame.iloc[i, 1:]  # Skip first column (class), get only pixels
        ith_image_arr = ith_image.to_numpy()
        ith_image= ith_image_arr.reshape(28,28)
        plt.imshow(ith_image, cmap=plt.get_cmap('gray'))
    # show the figure
    plt.show()

def MNIST_EnsembleLearning():
    data_frame = pd.read_csv('mnist_train_small.csv')
    columns_names = ['class'] + [f'pixel{i}' for i in range(1, 785)]
    data_frame.columns = columns_names

    print(data_frame.head(10))
    
    # Split data
    X_train, y_train, X_test, y_test = split_data(data_frame)
    
    # Create DecisionTree instance
    dt = DecisionTree(min_samples_split=2, max_depth=5)
    
    # First, find best thresholds for all pixels (for information)
    print("\n" + "="*80)
    print("STEP 1: Finding best thresholds for all pixels")
    print("="*80)
    best_thresholds, best_ginis = dt.find_best_thresholds_for_all_pixels(X_train, y_train)
    
    # Now recursively build tree to depth 5
    print("\n" + "="*80)
    print("STEP 2: Recursive tree building to depth 5")
    print("="*80)
    tree = dt.build_tree_recursive(X_train, y_train, depth=0, node_name="Root")
    dt.root = tree  # Save tree in object
    
    print("\n" + "="*80)
    print("COMPLETED: Tree built to depth", dt.max_depth)
    print("="*80)
    
    # STEP 3: Prediction on test set
    print("\n" + "="*80)
    print("STEP 3: Prediction on test set")
    print("="*80)
    
    # Convert y_test to numpy array
    if hasattr(y_test, 'values'):
        y_test = y_test.values
    y_test = np.array(y_test).astype(int)
    
    # Predict for entire X_test
    print("Predicting classes for test set...")
    y_pred = dt.predict(tree, X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print("="*80)
    
    # Print confusion matrix with headers
    print("      ", end="")
    for i in range(10):
        print(f"Pred {i:2d}", end="  ")
    print("\n" + "-"*80)
    
    for i in range(10):
        print(f"True {i:2d} |", end="")
        for j in range(10):
            print(f"{cm[i, j]:6d}", end="")
        print()
    
    print("="*80)
    
    # Additional statistics
    print("\nAdditional statistics:")
    print(f"Total number of test samples: {len(y_test)}")
    print(f"Correctly classified: {np.sum(y_test == y_pred)}")
    print(f"Incorrectly classified: {np.sum(y_test != y_pred)}")
    
    # Accuracy per class
    print("\nAccuracy per class:")
    for i in range(10):
        class_mask = y_test == i
        if np.sum(class_mask) > 0:
            class_accuracy = np.sum((y_test == i) & (y_pred == i)) / np.sum(class_mask)
            print(f"  Class {i}: {class_accuracy:.4f} ({class_accuracy*100:.2f}%)")
    
    # Visualize confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print("\nConfusion matrix saved to confusion_matrix.png")
    
    # Return tree for use on mnist_test.csv
    return dt, tree

def test_on_mnist_test(dt, tree):
    """
    Loads mnist_test.csv, makes predictions through trained tree
    and outputs accuracy and confusion matrix
    """
    print("\n" + "="*80)
    print("TESTING ON mnist_test.csv")
    print("="*80)
    
    # Load test file
    print("Loading mnist_test.csv...")
    test_data = pd.read_csv('mnist_test.csv', header=None)
    
    # Set column names (class + 784 pixels)
    columns_names = ['class'] + [f'pixel{i}' for i in range(1, 785)]
    test_data.columns = columns_names
    
    print(f"Loaded {len(test_data)} samples")
    
    # Split into X and y
    X_test = test_data.iloc[:, 1:785]
    y_test = test_data.iloc[:, 0]
    
    # Convert y_test to numpy array
    if hasattr(y_test, 'values'):
        y_test = y_test.values
    y_test = np.array(y_test).astype(int)
    
    # Make predictions
    print("Making predictions through trained tree...")
    y_pred = dt.predict(tree, X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n{'='*80}")
    print("TEST RESULTS ON mnist_test.csv:")
    print(f"{'='*80}")
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print("="*80)
    
    # Print confusion matrix with headers
    print("      ", end="")
    for i in range(10):
        print(f"Pred {i:2d}", end="  ")
    print("\n" + "-"*80)
    
    for i in range(10):
        print(f"True {i:2d} |", end="")
        for j in range(10):
            print(f"{cm[i, j]:6d}", end="")
        print()
    
    print("="*80)
    
    # Additional statistics
    print("\nAdditional statistics:")
    print(f"Total number of test samples: {len(y_test)}")
    print(f"Correctly classified: {np.sum(y_test == y_pred)}")
    print(f"Incorrectly classified: {np.sum(y_test != y_pred)}")
    
    # Accuracy per class
    print("\nAccuracy per class:")
    for i in range(10):
        class_mask = y_test == i
        if np.sum(class_mask) > 0:
            class_accuracy = np.sum((y_test == i) & (y_pred == i)) / np.sum(class_mask)
            correct = np.sum((y_test == i) & (y_pred == i))
            total = np.sum(class_mask)
            print(f"  Class {i}: {class_accuracy:.4f} ({class_accuracy*100:.2f}%) - {correct}/{total}")

if __name__ == "__main__":
    dt, tree = MNIST_EnsembleLearning()
    
    # Test on mnist_test.csv
    test_on_mnist_test(dt, tree)
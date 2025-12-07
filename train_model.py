"""
Seed Quality Model Training Script
==================================
Trains ML model on seed dataset and saves for deployment
"""

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
import logging
from glob import glob

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==================== FEATURE EXTRACTION ====================

def extract_features_from_image(image_path):
    """
    Extract morphological and color features from seed image
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            logger.warning(f"Could not load image: {image_path}")
            return None
        
        # Convert to grayscale and HSV
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Threshold to binary
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            logger.warning(f"No seed detected in: {image_path}")
            return None
        
        # Get largest contour
        cnt = max(contours, key=cv2.contourArea)
        
        # SHAPE FEATURES
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        
        if len(cnt) >= 5:
            ellipse = cv2.fitEllipse(cnt)
            (center, (major, minor), angle) = ellipse
            aspect_ratio = major / (minor + 1e-5)
            major_axis = major
            minor_axis = minor
        else:
            major_axis = minor_axis = np.sqrt(area / np.pi)
            aspect_ratio = 1.0
        
        circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-5)
        compactness = (perimeter ** 2) / (4 * np.pi * area + 1e-5)
        
        # COLOR FEATURES (HSV)
        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [cnt], 0, 255, -1)
        
        seed_pixels_h = hsv[:, :, 0][mask == 255]
        seed_pixels_s = hsv[:, :, 1][mask == 255]
        seed_pixels_v = hsv[:, :, 2][mask == 255]
        
        mean_hue = np.mean(seed_pixels_h) if len(seed_pixels_h) > 0 else 0
        mean_sat = np.mean(seed_pixels_s) / 255.0 if len(seed_pixels_s) > 0 else 0
        mean_val = np.mean(seed_pixels_v) / 255.0 if len(seed_pixels_v) > 0 else 0
        
        std_hue = np.std(seed_pixels_h) if len(seed_pixels_h) > 0 else 0
        std_sat = np.std(seed_pixels_s) / 255.0 if len(seed_pixels_s) > 0 else 0
        
        # TEXTURE FEATURES
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
        contrast = np.std(gray[mask == 255])
        brightness = np.mean(gray[mask == 255]) / 255.0
        
        # Feature vector
        features = [
            area, perimeter, major_axis, minor_axis, aspect_ratio,
            circularity, compactness, mean_hue / 180.0, mean_sat, mean_val,
            std_hue / 180.0, std_sat, edge_density, contrast / 255.0, brightness
        ]
        
        return features
    
    except Exception as e:
        logger.error(f"Error processing {image_path}: {str(e)}")
        return None

# ==================== DATASET PREPARATION ====================

def create_sample_dataset():
    """
    Create a sample dataset CSV if it doesn't exist
    In real project, replace with actual seed images and labels
    """
    dataset_path = 'data/seeds_dataset.csv'
    
    if os.path.exists(dataset_path):
        logger.info(f"Dataset already exists: {dataset_path}")
        return True
    
    # Create sample data (simulated features)
    np.random.seed(42)
    
    data = []
    
    # Premium seeds (large, circular, good color)
    for i in range(50):
        features = [
            np.random.uniform(450, 550),  # area
            np.random.uniform(80, 95),    # perimeter
            np.random.uniform(30, 35),    # major_axis
            np.random.uniform(25, 30),    # minor_axis
            np.random.uniform(1.1, 1.3),  # aspect_ratio
            np.random.uniform(0.85, 0.95),# circularity (good)
            np.random.uniform(1.05, 1.20),# compactness
            np.random.uniform(0.20, 0.30),# mean_hue
            np.random.uniform(0.55, 0.75),# mean_sat
            np.random.uniform(0.85, 0.95),# mean_val (bright)
            np.random.uniform(0.05, 0.15),# std_hue
            np.random.uniform(0.05, 0.15),# std_sat
            np.random.uniform(0.05, 0.10),# edge_density (smooth)
            np.random.uniform(0.30, 0.45),# contrast
            np.random.uniform(0.85, 0.95) # brightness
        ]
        data.append(features + ['Premium'])
    
    # Standard seeds
    for i in range(50):
        features = [
            np.random.uniform(350, 450),
            np.random.uniform(70, 85),
            np.random.uniform(25, 30),
            np.random.uniform(20, 25),
            np.random.uniform(1.2, 1.5),
            np.random.uniform(0.75, 0.85),
            np.random.uniform(1.20, 1.40),
            np.random.uniform(0.25, 0.35),
            np.random.uniform(0.50, 0.70),
            np.random.uniform(0.75, 0.85),
            np.random.uniform(0.10, 0.20),
            np.random.uniform(0.10, 0.25),
            np.random.uniform(0.10, 0.18),
            np.random.uniform(0.40, 0.55),
            np.random.uniform(0.75, 0.85)
        ]
        data.append(features + ['Standard'])
    
    # Regular seeds
    for i in range(40):
        features = [
            np.random.uniform(250, 350),
            np.random.uniform(60, 75),
            np.random.uniform(18, 25),
            np.random.uniform(15, 20),
            np.random.uniform(1.3, 1.8),
            np.random.uniform(0.65, 0.75),
            np.random.uniform(1.40, 1.70),
            np.random.uniform(0.30, 0.40),
            np.random.uniform(0.45, 0.65),
            np.random.uniform(0.65, 0.75),
            np.random.uniform(0.15, 0.30),
            np.random.uniform(0.20, 0.35),
            np.random.uniform(0.18, 0.28),
            np.random.uniform(0.50, 0.65),
            np.random.uniform(0.65, 0.75)
        ]
        data.append(features + ['Regular'])
    
    # Defective seeds (small, irregular, poor color)
    for i in range(35):
        features = [
            np.random.uniform(100, 250),
            np.random.uniform(40, 65),
            np.random.uniform(10, 20),
            np.random.uniform(8, 15),
            np.random.uniform(1.5, 2.5),
            np.random.uniform(0.45, 0.65),
            np.random.uniform(1.70, 2.50),
            np.random.uniform(0.35, 0.50),
            np.random.uniform(0.30, 0.50),
            np.random.uniform(0.40, 0.65),
            np.random.uniform(0.25, 0.45),
            np.random.uniform(0.30, 0.50),
            np.random.uniform(0.28, 0.45),
            np.random.uniform(0.55, 0.75),
            np.random.uniform(0.40, 0.60)
        ]
        data.append(features + ['Defective'])
    
    # Create DataFrame
    columns = [
        'area', 'perimeter', 'major_axis', 'minor_axis', 'aspect_ratio',
        'circularity', 'compactness', 'mean_hue', 'mean_sat', 'mean_val',
        'std_hue', 'std_sat', 'edge_density', 'contrast', 'brightness', 'quality'
    ]
    
    df = pd.DataFrame(data, columns=columns)
    
    # Save dataset
    os.makedirs('data', exist_ok=True)
    df.to_csv(dataset_path, index=False)
    logger.info(f"✓ Sample dataset created: {dataset_path} ({len(df)} samples)")
    
    return True

def load_dataset(csv_path):
    """Load dataset from CSV"""
    try:
        df = pd.read_csv(csv_path)
        logger.info(f"✓ Dataset loaded: {len(df)} samples, {len(df.columns)} features")
        return df
    except Exception as e:
        logger.error(f"Error loading dataset: {str(e)}")
        return None

# ==================== MODEL TRAINING ====================

def train_model(X, y):
    """
    Train Random Forest classifier
    """
    logger.info("Training Random Forest classifier...")
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    logger.info("✓ Model training complete")
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    logger.info(f"\n📊 Model Performance:")
    logger.info(f"   Accuracy:  {accuracy:.4f}")
    logger.info(f"   F1-Score:  {f1:.4f}")
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    logger.info(f"   CV Scores: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    # Confusion matrix
    logger.info(f"\n📈 Classification Report:")
    logger.info(classification_report(y_test, y_pred))
    
    # Feature importance
    logger.info(f"\n🎯 Feature Importance (Top 5):")
    feature_names = [
        'area', 'perimeter', 'major_axis', 'minor_axis', 'aspect_ratio',
        'circularity', 'compactness', 'mean_hue', 'mean_sat', 'mean_val',
        'std_hue', 'std_sat', 'edge_density', 'contrast', 'brightness'
    ]
    
    importance = model.feature_importances_
    top_indices = np.argsort(importance)[::-1][:5]
    
    for idx in top_indices:
        logger.info(f"   {feature_names[idx]:15s}: {importance[idx]:.4f}")
    
    return model, scaler, accuracy, f1

def save_model(model, scaler, model_path='models/seed_model.pkl', scaler_path='models/scaler.pkl'):
    """Save trained model and scaler"""
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    
    logger.info(f"✓ Model saved: {model_path}")
    logger.info(f"✓ Scaler saved: {scaler_path}")

# ==================== MAIN ====================

def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("Seed Quality Classification - Model Training")
    logger.info("=" * 60)
    
    # Create sample dataset if needed
    create_sample_dataset()
    
    # Load dataset
    df = load_dataset('data/seeds_dataset.csv')
    if df is None:
        logger.error("Failed to load dataset")
        return
    
    # Prepare features and labels
    feature_columns = [col for col in df.columns if col != 'quality']
    X = df[feature_columns].values
    y = df['quality'].values
    
    logger.info(f"\nDataset Statistics:")
    logger.info(f"   Total samples: {len(X)}")
    logger.info(f"   Features: {len(feature_columns)}")
    logger.info(f"   Classes: {len(np.unique(y))}")
    logger.info(f"   Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    # Train model
    model, scaler, accuracy, f1 = train_model(X, y)
    
    # Save model
    save_model(model, scaler)
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ Training complete! Model is ready for deployment.")
    logger.info("=" * 60)
    logger.info("\nNext steps:")
    logger.info("1. Place your trained model in 'models/' directory")
    logger.info("2. Run: python app.py")
    logger.info("3. Visit: http://localhost:5000")

if __name__ == '__main__':
    main()
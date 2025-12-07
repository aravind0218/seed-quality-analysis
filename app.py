"""
Seed Quality Analyzer - Flask Backend
=====================================
API server for seed quality classification using ML
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import cv2
import numpy as np
import joblib
import base64
from io import BytesIO
from PIL import Image
from datetime import datetime
import os
import logging

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model and scaler
model = None
scaler = None
analysis_history = []

# ==================== FEATURE EXTRACTION ====================

def extract_features_from_image(image_path_or_array):
    """
    Extract morphological and color features from seed image
    Returns: numpy array of 15+ features
    """
    try:
        # Load image
        if isinstance(image_path_or_array, str):
            img = cv2.imread(image_path_or_array)
        else:
            img = image_path_or_array
        
        if img is None:
            raise ValueError("Could not load image")
        
        # Convert to grayscale and HSV
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Threshold to binary (separate seed from background)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            raise ValueError("No seed detected in image")
        
        # Get largest contour (main seed)
        cnt = max(contours, key=cv2.contourArea)
        
        # SHAPE FEATURES
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        
        # Ellipse fitting
        if len(cnt) >= 5:
            ellipse = cv2.fitEllipse(cnt)
            (center, (major, minor), angle) = ellipse
            aspect_ratio = major / (minor + 1e-5)
            major_axis = major
            minor_axis = minor
        else:
            major_axis = minor_axis = np.sqrt(area / np.pi)
            aspect_ratio = 1.0
        
        # Circularity (4π × area / perimeter²)
        circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-5)
        
        # Compactness
        compactness = (perimeter ** 2) / (4 * np.pi * area + 1e-5)
        
        # COLOR FEATURES (HSV)
        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [cnt], 0, 255, -1)
        
        # Extract seed region
        seed_pixels_h = hsv[:, :, 0][mask == 255]
        seed_pixels_s = hsv[:, :, 1][mask == 255]
        seed_pixels_v = hsv[:, :, 2][mask == 255]
        
        mean_hue = np.mean(seed_pixels_h) if len(seed_pixels_h) > 0 else 0
        mean_sat = np.mean(seed_pixels_s) / 255.0 if len(seed_pixels_s) > 0 else 0
        mean_val = np.mean(seed_pixels_v) / 255.0 if len(seed_pixels_v) > 0 else 0
        
        std_hue = np.std(seed_pixels_h) if len(seed_pixels_h) > 0 else 0
        std_sat = np.std(seed_pixels_s) / 255.0 if len(seed_pixels_s) > 0 else 0
        
        # TEXTURE FEATURES
        # Edge detection
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
        
        # Contrast (standard deviation)
        contrast = np.std(gray[mask == 255])
        
        # Brightness
        brightness = np.mean(gray[mask == 255]) / 255.0
        
        # Feature vector
        features = np.array([
            area,                  # 0
            perimeter,             # 1
            major_axis,            # 2
            minor_axis,            # 3
            aspect_ratio,          # 4
            circularity,           # 5
            compactness,           # 6
            mean_hue / 180.0,      # 7 (normalize to 0-1)
            mean_sat,              # 8
            mean_val,              # 9
            std_hue / 180.0,       # 10
            std_sat,               # 11
            edge_density,          # 12
            contrast / 255.0,      # 13
            brightness             # 14
        ])
        
        return features
    
    except Exception as e:
        logger.error(f"Feature extraction error: {str(e)}")
        raise

def interpret_features(features, quality_label):
    """
    Interpret extracted features into human-readable quality metrics
    """
    area, perimeter, major, minor, aspect, circularity, compactness, h, s, v, sh, ss, edge, contrast, brightness = features
    
    # Shape regularity: circularity close to 1 is better (round)
    shape_regularity = min(circularity * 100, 100)
    
    # Size assessment
    if area > 400:
        size_assessment = "Large"
    elif area > 250:
        size_assessment = "Good"
    elif area > 150:
        size_assessment = "Small"
    else:
        size_assessment = "Too Small"
    
    # Color uniformity: lower std dev is better
    color_uniformity = max(0, 100 - (sh + ss) * 50)
    
    # Surface texture: lower edge density = smoother
    if edge < 0.05:
        texture = "Smooth"
    elif edge < 0.15:
        texture = "Good"
    elif edge < 0.30:
        texture = "Rough"
    else:
        texture = "Damaged"
    
    # Color quality
    if quality_label in ['Premium', 'Standard']:
        color_quality = "Excellent" if v > 0.85 else "Good"
    else:
        color_quality = "Fair" if v > 0.70 else "Poor"
    
    return {
        "shape_regularity": round(shape_regularity),
        "size_assessment": size_assessment,
        "color_uniformity": round(color_uniformity),
        "texture_quality": texture,
        "color_quality": color_quality,
        "brightness_level": "High" if brightness > 0.7 else "Medium" if brightness > 0.4 else "Low"
    }

# ==================== MODEL LOADING ====================

def load_model():
    """Load pre-trained model and scaler"""
    global model, scaler
    try:
        model_path = 'models/seed_model.pkl'
        scaler_path = 'models/scaler.pkl'
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            logger.info("✓ Model and scaler loaded successfully")
            return True
        else:
            logger.warning("⚠ Model files not found. Run train_model.py first.")
            return False
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

# ==================== API ENDPOINTS ====================

@app.route('/')
def index():
    """Serve frontend HTML"""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_seed():
    """
    Main analysis endpoint
    Receives base64 image, extracts features, predicts quality
    """
    try:
        if model is None or scaler is None:
            return jsonify({"error": "Model not loaded. Train model first."}), 500
        
        # Get image from request
        data = request.json
        if 'image' not in data:
            return jsonify({"error": "No image provided"}), 400
        
        # Decode base64 image
        image_data = data['image']
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        image_array = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        # Resize for consistency
        image_array = cv2.resize(image_array, (256, 256))
        
        # Extract features
        features = extract_features_from_image(image_array)
        
        # Scale features
        features_scaled = scaler.transform([features])
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        confidence = round(max(probabilities) * 100)
        
        # Map prediction to quality label
        class_names = ['Defective', 'Premium', 'Regular', 'Standard']
        if hasattr(model, 'classes_'):
            class_names = list(model.classes_)
        
        quality_label = class_names[prediction] if prediction < len(class_names) else 'Unknown'
        
        # Interpret features
        metrics = interpret_features(features, quality_label)
        
        # Prepare response
        result = {
            "quality": quality_label,
            "confidence": confidence,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
            "features_raw": {
                "area": round(features[0], 2),
                "perimeter": round(features[1], 2),
                "aspect_ratio": round(features[4], 2),
                "circularity": round(features[5], 3),
                "color_uniformity": round(features[8] * 100, 1)
            }
        }
        
        # Add to history
        analysis_history.append({
            "quality": quality_label,
            "confidence": confidence,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        
        logger.info(f"✓ Analysis complete: {quality_label} ({confidence}%)")
        return jsonify(result), 200
    
    except Exception as e:
        logger.error(f"Analysis error: {str(e)}")
        return jsonify({"error": str(e)}), 400

@app.route('/api/history', methods=['GET'])
def get_history():
    """Get analysis history"""
    return jsonify({"history": analysis_history[-20:]}), 200

@app.route('/api/clear-history', methods=['POST'])
def clear_history():
    """Clear analysis history"""
    global analysis_history
    analysis_history = []
    return jsonify({"message": "History cleared"}), 200

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get analysis statistics"""
    if len(analysis_history) == 0:
        return jsonify({
            "total_analyses": 0,
            "quality_distribution": {},
            "avg_confidence": 0
        }), 200
    
    quality_counts = {}
    total_confidence = 0
    
    for analysis in analysis_history:
        quality = analysis['quality']
        quality_counts[quality] = quality_counts.get(quality, 0) + 1
        total_confidence += analysis['confidence']
    
    return jsonify({
        "total_analyses": len(analysis_history),
        "quality_distribution": quality_counts,
        "avg_confidence": round(total_confidence / len(analysis_history), 1)
    }), 200

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    model_loaded = model is not None and scaler is not None
    return jsonify({
        "status": "healthy",
        "model_loaded": model_loaded,
        "timestamp": datetime.now().isoformat()
    }), 200

# ==================== ERROR HANDLERS ====================

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({"error": "Internal server error"}), 500

# ==================== MAIN ====================

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Load model
    model_loaded = load_model()
    
    if not model_loaded:
        logger.warning("Starting in demo mode - train model first!")
    
    # Run server
    app.run(debug=True, host='0.0.0.0', port=5000)
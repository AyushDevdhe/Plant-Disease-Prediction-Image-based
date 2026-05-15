from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageEnhance
import io
import os
import numpy as np
from collections import Counter
import cv2
import pandas as pd

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Define classes - 39 classes
classes = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Raspberry___healthy',
    'Soybean___healthy',
    'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch',
    'Strawberry___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy',
    'Background_without_leaves'
]

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 Using device: {device}")

# ============= Test Time Augmentation Transforms =============


def create_tta_transforms():
    """Create multiple augmentation transforms"""
    return [
        # Original
        transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        # Horizontal flip
        transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        # Slight rotation
        transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        # Color jitter
        transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        # Center crop
        transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    ]


tta_transforms = create_tta_transforms()

# ============= Image Enhancement =============


def enhance_image(img):
    """Apply CLAHE and sharpening for better features"""
    # Convert to numpy
    img_np = np.array(img)

    # Apply CLAHE
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)

    # Convert back to PIL
    enhanced_img = Image.fromarray(enhanced)

    # Enhance sharpness
    enhancer = ImageEnhance.Sharpness(enhanced_img)
    enhanced_img = enhancer.enhance(1.5)

    return enhanced_img


# ============= Load ResNet50 Model =============
print("\n[1/2] Loading ResNet50 model...")
resnet_model = None
try:
    resnet_model = models.resnet50(pretrained=False)
    num_classes = 39
    resnet_model.fc = nn.Linear(resnet_model.fc.in_features, num_classes)
    resnet_model.load_state_dict(torch.load(
        "trained_model.pth", map_location=device))
    resnet_model = resnet_model.to(device)
    resnet_model.eval()
    print("✅ ResNet50 loaded successfully!")
except Exception as e:
    print(f"❌ ResNet50 loading failed: {e}")

print(f"\n[2/2] ✅ Model ready with TTA + Multi-Scale + CLAHE")

# ============= TTA Prediction =============


def predict_with_tta(img):
    """Predict with Test Time Augmentation"""
    if resnet_model is None:
        return None, 0.0

    try:
        all_predictions = []
        all_confidences = []

        # Enhance image
        enhanced_img = enhance_image(img)

        # Run on multiple augmented versions
        for transform in tta_transforms:
            img_tensor = transform(enhanced_img).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = resnet_model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

            pred_class = classes[predicted.item()]
            conf_score = confidence.item()

            all_predictions.append(pred_class)
            all_confidences.append(conf_score)

        # Majority voting
        pred_counter = Counter(all_predictions)
        most_common_pred = pred_counter.most_common(1)[0][0]

        # Average confidence
        avg_confidence = np.mean([
            conf for pred, conf in zip(all_predictions, all_confidences)
            if pred == most_common_pred
        ])

        return most_common_pred, avg_confidence

    except Exception as e:
        print(f"⚠️ TTA error: {e}")
        return None, 0.0

# ============= Multi-Scale Prediction =============


def predict_with_multiscale(img):
    """Predict at multiple scales"""
    if resnet_model is None:
        return None, 0.0

    try:
        scales = [224, 256, 288]
        all_preds = []
        all_confs = []

        enhanced_img = enhance_image(img)

        for scale in scales:
            transform = transforms.Compose([
                transforms.Resize((scale, scale)),
                transforms.CenterCrop((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [
                                     0.229, 0.224, 0.225])
            ])

            img_tensor = transform(enhanced_img).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = resnet_model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

            all_preds.append(classes[predicted.item()])
            all_confs.append(confidence.item())

        # Majority vote
        pred_counter = Counter(all_preds)
        final_pred = pred_counter.most_common(1)[0][0]
        avg_conf = np.mean(
            [c for p, c in zip(all_preds, all_confs) if p == final_pred])

        return final_pred, avg_conf

    except Exception as e:
        print(f"⚠️ Multi-scale error: {e}")
        return None, 0.0

# ============= Advanced Ensemble =============


def advanced_predict(img):
    """Combine TTA and Multi-Scale"""

    print("\n  🔍 Running TTA (5 augmentations)...")
    tta_pred, tta_conf = predict_with_tta(img)

    print("  🔍 Running Multi-Scale (3 sizes)...")
    ms_pred, ms_conf = predict_with_multiscale(img)

    # Combine predictions
    predictions = []
    if tta_pred:
        predictions.append((tta_pred, tta_conf * 0.6))  # 60% weight
        print(f"  ✓ TTA: {tta_pred} ({tta_conf*100:.1f}%)")

    if ms_pred:
        predictions.append((ms_pred, ms_conf * 0.4))  # 40% weight
        print(f"  ✓ Multi-Scale: {ms_pred} ({ms_conf*100:.1f}%)")

    if not predictions:
        return None, 0.0

    # Weighted voting
    class_scores = {}
    for pred_class, weighted_score in predictions:
        class_scores[pred_class] = class_scores.get(
            pred_class, 0) + weighted_score

    final_class = max(class_scores, key=class_scores.get)
    final_confidence = class_scores[final_class]

    # Agreement boost
    agreement = sum(1 for pred, _ in predictions if pred == final_class)
    if agreement == len(predictions):
        final_confidence = min(1.0, final_confidence *
                               1.1)  # 10% boost if all agree

    return final_class, final_confidence


# Load supplement information
supplement_data = {}
try:
    df = pd.read_csv("supplement_info.csv")
    supplement_data = dict(zip(df['disease'], df['supplement']))
    print(f"✅ Loaded {len(supplement_data)} supplement entries.")
except Exception as e:
    print(f"⚠️ Could not load supplement_info.csv: {e}")


# ============= FLASK ROUTES =============


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/index')
def index():
    return render_template('index.html')


@app.route('/market')
def market():
    return render_template('market.html')


@app.route('/contact')
def contact():
    return render_template('contact-us.html')


@app.route('/submit', methods=['POST'])
def submit():
    if resnet_model is None:
        return render_template('submit.html',
                               error='Model not loaded. Please check trained_model.pth')

    file = request.files.get('file') or request.files.get('image')

    if not file or file.filename == '':
        return render_template('submit.html',
                               error='No file selected. Please upload an image.')

    try:
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')

        print("\n" + "="*60)
        print("🚀 ADVANCED PREDICTION (TTA + Multi-Scale + CLAHE)")
        print("="*60)

        final_class, final_confidence = advanced_predict(img)

        if final_class is None:
            return render_template('submit.html',
                                   error='Could not make prediction.')

        # Clean prediction for display
        prediction = final_class.replace('___', ' - ').replace('_', ' ')
        confidence_str = f"{final_confidence * 100:.2f}%"

        supplement = "No supplement information available for this disease."

        # ✅ Load supplement info from updated CSV
        supplement_csv = os.path.join(app.root_path, "supplement_info.csv")

        if os.path.exists(supplement_csv):
            import csv
            with open(supplement_csv, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['Detected Disease'].strip().lower() == prediction.strip().lower():
                        s_text = row['Recommended Supplement']
                        amazon = row.get('Amazon Link', '#')
                        bighaat = row.get('BigHaat Link', '#')
                        agrostar = row.get('AgroStar Link', '#')

                        # ✅ Styled clickable buttons
                        supplement = f"""
                            <div>
                                <p>{s_text}</p>
                                <div style='margin-top:10px; display:flex; flex-wrap:wrap; gap:10px;'>
                                    <a href='{amazon}' target='_blank' 
                                       style='background-color:#FF9900;color:white;
                                              padding:8px 16px;border-radius:20px;
                                              text-decoration:none;'>
                                       🛒 Buy on Amazon
                                    </a>
                                    <a href='{bighaat}' target='_blank' 
                                       style='background-color:#2E8B57;color:white;
                                              padding:8px 16px;border-radius:20px;
                                              text-decoration:none;'>
                                       🌿 Buy on BigHaat
                                    </a>
                                    <a href='{agrostar}' target='_blank' 
                                       style='background-color:#008CBA;color:white;
                                              padding:8px 16px;border-radius:20px;
                                              text-decoration:none;'>
                                       🚜 Buy on AgroStar
                                    </a>
                                </div>
                            </div>
                        """
                        break

        print(f"\n✅ FINAL: {prediction} ({confidence_str})")
        print(f"🧪 Supplement: {supplement}")
        print("="*60 + "\n")

        return render_template('submit.html',
                               prediction=prediction,
                               confidence=confidence_str,
                               supplement=supplement)

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        print(f"❌ {error_msg}")
        return render_template('submit.html', error=error_msg)








@app.route('/predict', methods=['POST'])
def predict():
    if resnet_model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    file = request.files.get('file') or request.files.get('image')
    if not file:
        return jsonify({'error': 'No file uploaded'}), 400

    try:
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')

        final_class, final_confidence = advanced_predict(img)

        if final_class is None:
            return jsonify({'error': 'Could not make prediction'}), 500

        result = {
            'prediction': final_class.replace('___', ' - ').replace('_', ' '),
            'confidence': f"{final_confidence*100:.2f}%",
            'confidence_score': final_confidence * 100,
            'raw_class': final_class,
            'techniques': ['TTA', 'Multi-Scale', 'CLAHE']
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': resnet_model is not None,
        'techniques': ['TTA', 'Multi-Scale', 'CLAHE', 'Ensemble'],
        'device': str(device)
    })


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🌿 CultiKure - Advanced Plant Disease Detection")
    print("="*60)
    print(f"🌐 Server: http://0.0.0.0:5000")
    print(f"🔬 Techniques: TTA + Multi-Scale + CLAHE")
    print(f"💻 Device: {device}")
    print("="*60 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)



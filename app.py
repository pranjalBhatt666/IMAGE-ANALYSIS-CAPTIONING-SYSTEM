from flask import Flask, render_template, request, url_for
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
import os
from datetime import datetime
import random
from ultralytics import YOLO
import cv2
import json

app = Flask(__name__)

# Folder to save uploaded images
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Choose device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model ONCE (fast after first run)
print("Loading BLIP model...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)
print("Model Loaded ✅")

# Load YOLO model for object detection
print("Loading YOLO model...")
yolo_model = YOLO("yolov8n.pt")  # Using lightweight version
print("YOLO Model Loaded ✅")


def detect_objects(image_path):
    """Detect objects in image using YOLO"""
    try:
        # Run YOLO detection
        results = yolo_model(image_path)
        
        # Extract detected objects
        detected_objects = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = yolo_model.names[class_id]
                
                # Only include objects with confidence > 50%
                if confidence > 0.5:
                    detected_objects.append({
                        "label": label,
                        "confidence": round(confidence * 100, 1)  # Convert to percentage
                    })
        
        # Remove duplicates and sort by confidence (highest first)
        unique_objects = {}
        for obj in detected_objects:
            if obj["label"] not in unique_objects or obj["confidence"] > unique_objects[obj["label"]]:
                unique_objects[obj["label"]] = obj["confidence"]
        
        # Convert back to list and sort
        final_objects = [{"label": label, "confidence": conf} 
                        for label, conf in unique_objects.items()]
        final_objects.sort(key=lambda x: x["confidence"], reverse=True)
        
        return final_objects
        
    except Exception as e:
        print(f"Object detection error: {e}")
        return []


def generate_caption_variations(image_path, mode="normal"):
    """Generate 3 different caption variations for battle mode"""
    variations = []
    
    # Generate first variation (normal)
    caption1 = generate_caption(image_path, mode)
    variations.append(caption1)
    
    # Generate second variation (different approach)
    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        # Variation 2: Different generation parameters
        output_ids2 = model.generate(
            **inputs,
            max_length=30,
            num_beams=4,
            temperature=1.2,  # More creative
            do_sample=True,
            top_p=0.9
        )
    
    caption2 = processor.decode(output_ids2[0], skip_special_tokens=True).strip()
    
    # Variation 3: Even more creative
    with torch.no_grad():
        output_ids3 = model.generate(
            **inputs,
            max_length=35,
            num_beams=3,
            temperature=1.5,  # Most creative
            do_sample=True,
            top_p=0.8
        )
    
    caption3 = processor.decode(output_ids3[0], skip_special_tokens=True).strip()
    
    variations.append(caption2)
    variations.append(caption3)
    
    # Remove duplicates and ensure we have 3 unique variations
    unique_variations = []
    for caption in variations:
        if caption not in unique_variations and len(caption) > 10:
            unique_variations.append(caption)
    
    # If we don't have 3 unique, generate more
    while len(unique_variations) < 3:
        with torch.no_grad():
            output_ids_extra = model.generate(
                **inputs,
                max_length=25,
                num_beams=5,
                temperature=1.1,
                do_sample=True
            )
        extra_caption = processor.decode(output_ids_extra[0], skip_special_tokens=True).strip()
        if extra_caption not in unique_variations:
            unique_variations.append(extra_caption)
    
    return unique_variations[:3]  # Return exactly 3 variations


def generate_caption(image_path, mode="normal"):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=40 if mode == "detailed" else 20,
            num_beams=8 if mode == "detailed" else 5,
            temperature=1.3 if mode == "funny" else 1.0,
            top_p=0.9 if mode == "funny" else 1.0
        )

    caption = processor.decode(output_ids[0], skip_special_tokens=True).strip()

    # ✅ SHORT MODE (improved)
    if mode == "short":
        short = caption.split(",")[0]
        short = short.replace("a ", "").replace("the ", "").strip()
        caption = short.capitalize()

    # ✅ DETAILED MODE (improved storytelling)
    if mode == "detailed":
        templates = [
            "In this scene, we see {}.",
            "The photograph captures {}.",
            "This image shows {}.",
            "A highly detailed depiction of {}.",
            "The setting includes {}.",
            "A vivid moment featuring {}.",
            "The composition presents {}.",
            "Visually, it displays {}.",
            "The picture illustrates {}.",
            "A clear view of {}."
        ]
        caption = random.choice(templates).format(caption)

    # ✅ INSTAGRAM MODE ( influencer style)
    if mode == "instagram":
        hashtags = [
            "#Aesthetic #Vibes",
            "#Life #Moments",
            "#Photography #InstaPic",
            "#Style #Trending",
            "#InstaGood #LoveIt",
            "#DailyPost #Explore",
            "#Cute #Wow",
            "#PicturePerfect #Inspo"
        ]
        caption = f"{caption} ✨🔥 {random.choice(hashtags)}"

    # ✅ FUNNY MODE (improved)
    if mode == "funny":
        reactions = [
            "that's too funny",
            "I'm dying 😂",
            "bro what is this 💀",
            "no way 😆",
            "someone call the meme police",
            "this is comedy gold",
            "why is this so funny",
            "legendary 😂",
            "I can't stop laughing 🤣",
            "meme material right here",
            "what am I looking at 😭",
            "this goes straight to the meme page",
            "who allowed this 😂",
            "absolute chaos",
            "my eyes can't handle this",
            "send help I'm laughing"
        ]

        caption = f"{random.choice(reactions)}: {caption}"

    return caption


@app.route("/", methods=["GET", "POST"])
def index():
    caption = None
    image_url = None
    detected_objects = []
    caption_variations = None

    if request.method == "POST":
        if "image" not in request.files:
            return render_template("index.html", 
                                 caption=caption, 
                                 detected_objects=detected_objects,
                                 caption_variations=caption_variations,
                                 image_url=image_url)

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html", 
                                 caption=caption, 
                                 detected_objects=detected_objects,
                                 caption_variations=caption_variations,
                                 image_url=image_url)

        # Allowed extensions
        allowed_ext = (".jpg", ".jpeg", ".png", ".gif", ".bmp")
        if not file.filename.lower().endswith(allowed_ext):
            return render_template("index.html", 
                                 caption=caption, 
                                 detected_objects=detected_objects,
                                 caption_variations=caption_variations,
                                 image_url=image_url)

        # Save uploaded file
        filename = datetime.now().strftime("%Y%m%d_%H%M%S_") + file.filename.replace(" ", "_")
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        # Get caption mode
        mode = request.form.get("mode", "normal")
        
        # Check if battle mode is requested
        battle_mode = request.form.get('battle', 'false') == 'true'

        if battle_mode:
            # Generate 3 caption variations for battle
            caption_variations = generate_caption_variations(save_path, mode)
            caption = None  # No single caption in battle mode
        else:
            # Normal mode - single caption
            caption_variations = None
            caption = generate_caption(save_path, mode)
        
        # Always detect objects
        detected_objects = detect_objects(save_path)

        # URL for frontend preview
        image_url = url_for("static", filename=f"uploads/{filename}")

    return render_template("index.html", 
                         caption=caption, 
                         detected_objects=detected_objects,
                         caption_variations=caption_variations,
                         image_url=image_url)


if __name__ == "__main__":
    app.run(debug=True)
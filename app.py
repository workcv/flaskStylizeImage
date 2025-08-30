import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
from PIL import Image
import os
from flask import Flask, request, render_template, send_file, url_for, session
import io
import base64
import uuid
from datetime import datetime

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.secret_key = 'your-secret-key-here'  # Change this to a random secret key

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def load_or_download_model(model_url, local_model_path):
    """
    Load model from local path if exists, otherwise download and save it
    """
    if os.path.exists(local_model_path):
        print(f"Loading model from local cache: {local_model_path}")
        try:
            model = tf.saved_model.load(local_model_path)
            print("Model loaded successfully from local cache!")
            return model
        except Exception as e:
            print(f"Error loading local model: {e}")
            print("Downloading fresh model...")
    
    # Download and save the model
    print(f"Downloading model from: {model_url}")
    model = hub.load(model_url)
    
    # Save the model locally
    print(f"Saving model to: {local_model_path}")
    tf.saved_model.save(model, local_model_path)
    print("Model saved successfully!")
    
    return model

def preprocess(image, size=256):
    """
    Preprocess image for model input
    """
    image = np.array(image)
    image = tf.image.convert_image_dtype(image, tf.float32)  # Normalize
    image = tf.image.resize(image, (size, size))  # Resize
    image = image[tf.newaxis, :]  # Add batch dimension
    return image

def process_style_transfer(content_image, style_image):
    """
    Perform style transfer on the provided images
    """
    # Configuration
    MODEL_URL = 'https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2'
    LOCAL_MODEL_PATH = 'saved_style_transfer_model'
    
    # Create directory for saved model if it doesn't exist
    os.makedirs(os.path.dirname(LOCAL_MODEL_PATH) if os.path.dirname(LOCAL_MODEL_PATH) else '.', exist_ok=True)
    
    # Load or download the model
    model = load_or_download_model(MODEL_URL, LOCAL_MODEL_PATH)
    
    # Preprocess images to tensors
    content_tensor = preprocess(content_image)
    style_tensor = preprocess(style_image)
    
    # Do the style transfer!
    print("Performing style transfer...")
    stylized_image = model(tf.constant(content_tensor), tf.constant(style_tensor))[0]
    
    # Convert back to an image
    result = tf.squeeze(stylized_image, axis=0)  # Remove batch dim
    result = tf.image.convert_image_dtype(result, tf.uint8)  # Denormalize
    result = Image.fromarray(np.array(result))
    
    return result

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Check if both files are provided
        if 'content_image' not in request.files or 'style_image' not in request.files:
            return render_template('index.html', error='Please select both content and style images')
        
        content_file = request.files['content_image']
        style_file = request.files['style_image']
        
        if content_file.filename == '' or style_file.filename == '':
            return render_template('index.html', error='Please select both content and style images')
        
        try:
            # Open and process images
            content_image = Image.open(content_file.stream)
            style_image = Image.open(style_file.stream)
            
            # Perform style transfer
            result_image = process_style_transfer(content_image, style_image)
            
            # Generate a unique filename for this result
            result_id = str(uuid.uuid4())
            result_filename = f"result_{result_id}.jpg"
            result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
            
            # Save the result image
            result_image.save(result_path)
            
            # Store the filename in session for download
            session['result_filename'] = result_filename
            
            # Convert result to base64 for displaying in HTML
            buffered = io.BytesIO()
            result_image.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            
            return render_template('index.html', result_image=img_str, result_id=result_id)
            
        except Exception as e:
            return render_template('index.html', error=f'Error processing images: {str(e)}')
    
    return render_template('index.html')

@app.route('/download/<result_id>')
def download(result_id):
    # Verify the result exists
    result_filename = f"result_{result_id}.jpg"
    result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
    
    if not os.path.exists(result_path):
        return "File not found", 404
    
    # Send the processed image as a download
    return send_file(
        result_path,
        as_attachment=True,
        download_name=f'stylized_image_{result_id}.jpg',
        mimetype='image/jpeg'
    )

@app.route('/cleanup')
def cleanup():
    """Clean up old result files (optional)"""
    try:
        # Remove files older than 1 hour
        now = datetime.now()
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            if filename.startswith('result_') and filename.endswith('.jpg'):
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file_time = datetime.fromtimestamp(os.path.getctime(file_path))
                if (now - file_time).total_seconds() > 3600:  # 1 hour
                    os.remove(file_path)
        return "Cleanup completed"
    except Exception as e:
        return f"Error during cleanup: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
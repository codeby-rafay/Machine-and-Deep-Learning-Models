"""import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tkinter import Tk, filedialog

# Load the trained model
model = load_model('skin_type_classifier.h5')
labels = ['Dry', 'Normal', 'Oily']
IMG_SIZE = (224, 224)

# Open file dialog to select an image
Tk().withdraw()  # Hide the root window
file_path = filedialog.askopenfilename(
    title="Select an image for skin type prediction",
    filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
)

if file_path:
    # Load and preprocess the image
    img = cv2.imread(file_path)
    img = cv2.resize(img, IMG_SIZE)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Make prediction
    prediction = model.predict(img)
    label = labels[np.argmax(prediction)]

    # Show result
    print(f"Predicted Skin Type: {label}")

    # Optionally show image with result
    img_display = cv2.imread(file_path)
    cv2.putText(img_display, f'Skin Type: {label}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Prediction Result', img_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("No image selected.")"""


import numpy as np
import cv2
from tensorflow.keras.models import load_model
from flask import Flask, request, render_template_string
from PIL import Image
import io

app = Flask(__name__)

# Load trained model
model = load_model('skin_type_classifier.h5')
labels = ['Dry', 'Normal', 'Oily']
IMG_SIZE = (224, 224)

# HTML Form with CSS
HTML_FORM = '''
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Skin Type Predictor</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      background: #f4f7f8;
      display: flex;
      justify-content: center;
      align-items: center;
      height: 100vh;
      margin: 0;
    }

    .container {
      background: white;
      padding: 40px;
      border-radius: 15px;
      box-shadow: 0 0 20px rgba(0, 0, 0, 0.1);
      text-align: center;
      width: 100%;
      max-width: 400px;
    }

    h2 {
      color: #333;
      margin-bottom: 20px;
    }

    input[type="file"] {
      padding: 10px;
      border-radius: 5px;
      margin-bottom: 20px;
    }

    input[type="submit"] {
      background-color: #4CAF50;
      color: white;
      padding: 12px 20px;
      border: none;
      border-radius: 5px;
      cursor: pointer;
      font-size: 16px;
    }

    input[type="submit"]:hover {
      background-color: #45a049;
    }

    .result {
      margin-top: 20px;
      font-size: 20px;
      color: #333;
    }

    a {
      display: block;
      margin-top: 15px;
      color: #007BFF;
      text-decoration: none;
    }

    a:hover {
      text-decoration: underline;
    }
  </style>
</head>
<body>
  <div class="container">
    <h2>Skin Type Predictor</h2>
    <form method="post" enctype="multipart/form-data" action="/predict">
      <input type="file" name="image" required><br>
      <input type="submit" value="Upload & Predict">
    </form>
  </div>
</body>
</html>
'''

# Preprocess image
def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize(IMG_SIZE)
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# Home route
@app.route('/', methods=['GET'])
def index():
    return render_template_string(HTML_FORM)

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return "No image uploaded", 400

    image_file = request.files['image']
    image_bytes = image_file.read()

    try:
        img = preprocess_image(image_bytes)
        prediction = model.predict(img)
        predicted_label = labels[np.argmax(prediction)]

        return f'''
        <!doctype html>
        <html>
        <head>
          <title>Prediction Result</title>
          <style>
            body {{
              font-family: Arial, sans-serif;
              background: #f4f7f8;
              display: flex;
              justify-content: center;
              align-items: center;
              height: 100vh;
              margin: 0;
            }}
            .container {{
              background: white;
              padding: 40px;
              border-radius: 15px;
              box-shadow: 0 0 20px rgba(0, 0, 0, 0.1);
              text-align: center;
            }}
            h3 {{
              font-size: 24px;
              color: #333;
            }}
            a {{
              display: block;
              margin-top: 20px;
              color: #007BFF;
              text-decoration: none;
            }}
            a:hover {{
              text-decoration: underline;
            }}
          </style>
        </head>
        <body>
          <div class="container">
            <h3>Predicted Skin Type: {predicted_label}</h3>
            <a href="/">← Predict Another</a>
          </div>
        </body>
        </html>
        '''
    except Exception as e:
        return f"<h3>Error: {str(e)}</h3><br><a href='/'>Back</a>"

if __name__ == '__main__':
    app.run(debug=True)

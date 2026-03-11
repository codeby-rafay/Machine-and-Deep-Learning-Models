# import cv2
# import numpy as np
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing import image
# import tkinter as tk
# from tkinter import filedialog

# # Load the trained model
# model = load_model('eye_disease_model_in_use.h5')

# # Function to preprocess the image
# def preprocess_image(img_path):
#     frame = cv2.imread(img_path)
#     frame_resized = cv2.resize(frame, (224, 224))
#     frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
#     frame_array = image.img_to_array(frame_rgb) / 255.0
#     frame_array = np.expand_dims(frame_array, axis=0)
#     return frame_array

# # Function to open file dialog and select image
# def select_image():
#     root = tk.Tk()
#     root.withdraw()  # Hide the root window
#     file_path = filedialog.askopenfilename(title="Select an Image", filetypes=[("Image files", "*.jpg;*.jpeg;*.png;*.bmp")])
#     return file_path

# # Ask user to select the image
# image_path = select_image()

# # Preprocess the input image
# frame_array = preprocess_image(image_path)

# # Perform prediction
# prediction = model.predict(frame_array)

# # Get predicted class
# if prediction[0] < 0.5:
#     print("Myopia")
# else:
#     print("Normal")

# # Load the image again to draw the label on it
# frame = cv2.imread(image_path)

# # Add text to the image (prediction result)
# label = "Myopia" if prediction[0] < 0.5 else "Normal"
# cv2.putText(frame, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

# # Show the result
# cv2.imshow('Eye Classification', frame)

# # Wait for key press and close the window
# cv2.waitKey(0)
# cv2.destroyAllWindows()









# html and css included in python file


# import numpy as np
# import cv2
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing import image
# from flask import Flask, request, redirect, render_template_string

# # Initialize Flask
# app = Flask(__name__)

# # Load trained model
# model = load_model('eye_disease_model_in_use.h5')

# # Preprocess function
# def preprocess_image(file):
#     # Read file bytes into numpy array
#     file_bytes = np.frombuffer(file.read(), np.uint8)
#     frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

#     frame_resized = cv2.resize(frame, (224, 224))
#     frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
#     frame_array = image.img_to_array(frame_rgb) / 255.0
#     frame_array = np.expand_dims(frame_array, axis=0)
#     return frame_array

# # HTML + CSS template
# html_template = """
# <!DOCTYPE html>
# <html lang="en">
# <head>
#   <meta charset="UTF-8">
#   <meta name="viewport" content="width=device-width, initial-scale=1.0">
#   <title>Eye Disease Classifier</title>
#   <style>
#     body {
#       font-family: Arial, sans-serif;
#       background: linear-gradient(135deg, #1e3c72, #2a5298);
#       color: #fff;
#       display: flex;
#       justify-content: center;
#       align-items: center;
#       min-height: 100vh;
#       margin: 0;
#     }
#     .container {
#       background: rgba(255, 255, 255, 0.1);
#       padding: 30px;
#       border-radius: 16px;
#       box-shadow: 0 8px 25px rgba(0, 0, 0, 0.2);
#       text-align: center;
#       width: 400px;
#     }
#     h1 {
#       margin-bottom: 20px;
#       font-size: 24px;
#       color: #ffdd57;
#     }
#     input[type="file"] {
#       margin: 15px 0;
#       display: block;
#       color: #fff;
#     }
#     button {
#       margin-top: 15px;
#       padding: 10px 20px;
#       background: #00ffae;
#       color: #333;
#       border: none;
#       border-radius: 8px;
#       font-weight: bold;
#       cursor: pointer;
#       transition: background 0.3s ease;
#     }
#     button:hover {
#       background: #00d18c;
#     }
#     .result {
#       margin-top: 20px;
#       font-size: 20px;
#       font-weight: bold;
#       color: #00ffae;
#     }
#   </style>
# </head>
# <body>
#   <div class="container">
#     <h1>Eye Disease Classifier</h1>
#     <form action="/predict" method="post" enctype="multipart/form-data">
#       <input type="file" name="file" accept="image/*" required>
#       <button type="submit">Predict</button>
#     </form>
#     {% if result %}
#       <div class="result">Prediction: {{ result }}</div>
#     {% endif %}
#   </div>
# </body>
# </html>
# """

# @app.route("/", methods=["GET"])
# def index():
#     return render_template_string(html_template)

# @app.route("/predict", methods=["POST"])
# def predict():
#     if "file" not in request.files:
#         return redirect(request.url)

#     file = request.files["file"]
#     if file.filename == "":
#         return redirect(request.url)

#     if file:
#         # Preprocess directly from memory
#         frame_array = preprocess_image(file)
#         prediction = model.predict(frame_array)

#         # Assign label
#         label = "Myopia" if prediction[0] < 0.5 else "Normal"

#         return render_template_string(html_template, result=label)

# if __name__ == "__main__":
#     app.run(debug=True)






# code with flask (html and css included with pictures stored in static/uploads)

import os
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from flask import Flask, render_template, request, redirect, url_for

# Initialize Flask
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load trained model
model = load_model('eye_disease_model_in_use.h5')

# Preprocess function
def preprocess_image(img_path):
    frame = cv2.imread(img_path)
    frame_resized = cv2.resize(frame, (224, 224))
    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    frame_array = image.img_to_array(frame_rgb) / 255.0
    frame_array = np.expand_dims(frame_array, axis=0)
    return frame_array

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(request.url)

    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    if file:
        # Save file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # Preprocess & predict
        frame_array = preprocess_image(filepath)
        prediction = model.predict(frame_array)

        # Assign label
        label = "Myopia" if prediction[0] < 0.5 else "Normal"

        return render_template(
            'index.html',
            result=label,
            image_url=url_for('static', filename='uploads/' + file.filename)
        )

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)
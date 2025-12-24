from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# 1. Load your model
model = YOLO('best.pt')

# 2. Run inference on an image
# Change 'image.jpg' to your file path
results = model.predict(source='ISIC_0025955.jpg', conf=0.25)

for result in results:
    # 3. Use the .plot() method to draw boxes and labels
    # Returns a BGR numpy array (standard OpenCV format)
    annotated_frame = result.plot()

    # 4. Save the result to disk
    cv2.imwrite('output_detection.jpg', annotated_frame)

    # 5. Optional: Display the image using Matplotlib (good for Jupyter/Colab)
    # We convert BGR to RGB for correct color display
    img_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.axis('off')
    plt.show()
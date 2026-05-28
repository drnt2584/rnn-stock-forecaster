import keras_cv
from tensorflow import keras
import matplotlib.pyplot as plt

# Load the Stable Diffusion model
model = keras_cv.models.StableDiffusion(img_width=512, img_height=512)

# Generate images from a text prompt
prompt = "a futuristic hotel lobby with golden lighting, ultra-modern design"
images = model.text_to_image(prompt, batch_size=3)

# Display the images
plt.figure(figsize=(15, 5))
for i, img in enumerate(images):
    plt.subplot(1, 3, i + 1)
    plt.imshow(img)
    plt.axis("off")
plt.show()

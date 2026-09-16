import tensorflow as tf
import sys

model = tf.keras.models.load_model("cat_dog_model.keras")

image = tf.keras.utils.load_img(sys.argv[1])

image=image.resize((224,224))
image_array= tf.keras.utils.img_to_array(image)
image_array = tf.expand_dims(image_array,axis=0)

prediction=model.predict(image_array)
print(prediction)

if prediction[0][0] >= 0.5:
    print("Prediction: Dog")
    print("Confidence:", f"{prediction[0][0]*100:.2f}%")
else:
    print("Prediction: Cat")
    print("Confidence:", f"{(1 - prediction[0][0])*100:.2f}%")
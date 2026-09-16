# Cat vs Dog Image Classifier
This personal project directly acts on my interest in artificial intelligence/machine learning to build an accurate image classifier, using both TensorFlow and transfer learning skills to classify unseen images as either cats or dogs. The project allowed me to gain a deeper insight into the architecture behind machine learning, as well as the process in preproccessing data and training a model (Backend vs Frontend).

---

## Features
- Image perprocessing and resizing
- 80/10/10 training, validation and test split
- Transfer learning using MobileNetV2
- Binary classification using a sigmoid ouptut layer
- Model evaluation using test accuracy
- Confusion matrix for performance analysis
- Training and validation accuracy line graphs
- Training and validation loss line graphs
- Command-line predictions for a variety of unseen images

--- 

## Dataset
To improve efficiency and reflect this being my first Machine Learning personal project, the prediction model was trained using a downloaded dataset, "Cats vs Dogs", from TensorFlow Datasets. The set contained ~23,000 usable images, filtering out corrupt images, across two sorted classes:

- Cat
- Dog

The data was split into:
- 80% training data
- 10% validation data
- 10% test data

Additionally, preprocesing techniques were used to resize RGB colour images to a suitable 224x224 pixels in batches of 32 before being passed into the model; this both improves efficacy and efficiency in the 5 epoch training cycle, reducing local resource usage and allowing for higher test accuracy. 

---

## Model
To construct the base model for the classifier, pre-trained ImageNet weights were used alongside MobileNetV2; this, in turn, allows the classifier to take full advantage of transfer learning, making use of features from a much larger image dataset. 

To ensure that the pre-trained weights weren't updated during training, the base model was frozen and a Global Average Pooling layer was then added alongside a Dense output layer of 1 neuron to allow for binary classification of the images. 

Key model architecture:
- MobileNetV2 (pre-trained)
- Global Average Pooling
- Dense output layer (1 neuron, sigmoid activation - output turned into number between 0 and 1)

---

## Training
To minimise resource usage, yet still produce reliable and improving outputs, the model was trained for 5 epochs using an Adam optimiser and binary cross-entropy loss due to the use of two classes: "Cat" and "Dog". 

Training Configuration:
- Optimiser: Adam
- Loss Function: Binary cross-entropy
- Epochs: 5
- Batch Size: 32 images
- Image Size: 224x224 pixels

After each epoch has completed its runtime, both training and validation performance were recorded to ensure positive increments and monitor the model's performance. 

---

## Results
Across all used images of the test dataset, the trained classifier achieved approximately **78% test accuracy**. The test dataset was kept separate from the training and validation data, ensuring the final evaluation could measure how well the trained model performed on unseen images. 

### Confusion Matrix
To simply display the model's performance in predicting the class of the dataset images, I constructed a confusion matrix; the matrix denotes the actual class label alongside the predicted class label, with a value to suggest the accuracy in prediction of either class "Dog" or class "Cat". 

![Confusion Matrix](confusion_matrix.png)

### Training Performance - Accuracy and Loss Graphs
In order to effectively display the change in accuracy and loss of the classifier over the 5 epoch training cycle, two line graphs have been produced. 

#### Accuracy
![Training and Validation Accuracy](accuracy_graph.png)

#### Loss
![Training and Validation Loss](loss_graph.png)
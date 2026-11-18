print("Importing modules...", flush=True)
# Per https://github.com/tensorflow/tensorflow/issues/73487, try to reduce the
# warning message spam by logging only errors.  Some parts of Tensorflow won't
# get the memo and may still emit warning spam.
import logging, os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
logger = tf.get_logger()
logger.setLevel(logging.ERROR)

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import models
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras import mixed_precision
import numpy as np
import pathlib
from time import sleep
print("done!", flush=True)

IMG_SIZE = 180  # Images will be resized to a uniform IMG_SIZE * IMG_SIZE pixels.

#--------------------------------------------
# Seed the PRNGs for reproducible results.
np.random.seed(42)
tf.compat.v1.set_random_seed(54)

#-----------------------------------
# Enable 16 bit floating point.

# See https://www.tensorflow.org/guide/mixed_precision.
#
# Using IEEE-754 binary16 halves the memory requirements and speeds up computation.
#
# The Keras layers will expect binary16 inputs and will produce binary16 outputs.
#
# Keras automagically applies loss scaling to avoid underflow to zero in loss functions due to
# binary16 arithmetic.
mixed_precision.set_global_policy('mixed_float16')
os.environ['TF_ENABLE_AUTO_MIXED_PRECISION'] = '1'

#--------------------------
# Check for GPUs.
print("GPUs detected:", tf.config.list_physical_devices("GPU"))
if not tf.config.list_physical_devices("GPU"):
    print('\a')
    print(90*'*')
    print("*** ¡Cuidado, llamas! 🦙🦙🦙  ¡GPU not detected!  ¡Training will be much slower on a CPU! ***")
    print(90*'*')    
    sleep(2)
    
#--------------------------------------------------------------
# Build a ResNet-type model using Keras' functional style.

# Augment our data by performing transformations of the images to create new images.
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.2),
    ]
)

# The images are IMG_SIZE x IMG_SIZE  pixels.  They are RGB so there are 3 color channels.
inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))  # Input layer.
x = data_augmentation(inputs)  # Apply data augmentation.

x = layers.Rescaling(1.0/255.0)(x)  # Rescale to [0,1].
x = layers.Conv2D(filters=32,  # Compute the convolution with 32 different filters in this layer.
                  kernel_size=5,  # 5 x 5 filters (i.e., weighted sums of 5 x 5 pixel blocks).
                  use_bias=False)(x)  # use_bias=False means no constant term in the weighted sums of inputs.

for num_filters in (42,):
    residual = x

    x = layers.BatchNormalization()(x)  # This is a rescaling layer to maintain a reasonable magnitude of the gradients.
    x = layers.Activation("relu")(x)  # A RelU layer: relu(x) = x if x > 0 else 0.
    x = layers.SeparableConv2D(num_filters, 3, padding="same", use_bias=False)(x)

    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)  # Downsample by choosing the maximum of 3 x 3 blocks of pixels.

    # Here comes the ResNet feature.  The input to the 7 preceding layers at the top of the loop
    # jumps over those layers and is fed into a convolutional layer, then combined with the output
    # of the 7 preceding layers.
    residual = layers.Conv2D(num_filters, 1, strides=2, padding="same", use_bias=False)(residual)
    x = layers.add([x, residual])

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x)  # Randomly knock out signals.
outputs = layers.Dense(1, activation="sigmoid")(x)  # The sigmoid function yields cat/dog probabilities.

model = keras.Model(inputs=inputs, outputs=outputs)

model.compile(loss="binary_crossentropy",
              optimizer="rmsprop",
              metrics=["accuracy"])

model.summary()

#--------------------------------------------------------------
# Build a model using Keras' sequential style.

model = models.Sequential()
# The images are IMG_SIZE x IMG_SIZE  pixels.  They are RGB so there are 3 color channels.
model.add(layers.InputLayer(shape=[IMG_SIZE, IMG_SIZE, 3]))

# Image augmentation.
model.add(layers.RandomFlip("horizontal"))
model.add(layers.RandomRotation(0.1))
model.add(layers.RandomZoom(0.2))

# Rescaling.
model.add(layers.Rescaling(scale=1.0/255.0))

# Convolutional and pooling layers.
model.add(layers.Conv2D(32, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Conv2D(128, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Conv2D(256, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Conv2D(512, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Flatten())

# The finale: a dense layer + a sigmoidal layer.
model.add(layers.Dense(512, activation='relu'))
# model.add(layers.Dropout(0.5))
model.add(layers.Dense(1, activation='sigmoid', dtype='float32'))

model.compile(loss="binary_crossentropy",
              optimizer="rmsprop",
              metrics=["accuracy"])

model.summary()

#----------------------------
# Callbacks for training.

# Stop if 10 epochs (patience=10) elapse with no improvement
# in the validation accuracy (monitor='val_accuracy').
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy', 
    patience=10,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=0.00001,
    verbose=1
)

# Save the best model (as measured by validation accuracy) seen to date.
# Models are not guaranteed to be monotonically improving during training.
checkpoint_path = 'dogs-vs-cats.keras'
save_best = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    monitor='val_accuracy',
    mode='max',
    verbose=1,
    save_best_only=True
)

#--------------------------
# Hoover up the data.
data_dir = pathlib.Path("/scratch/rmlewi/dogs-vs-cats-train")

print("Building datasets...", end='', flush=True)
train_dataset, validation_dataset = image_dataset_from_directory(
    data_dir,
    subset="both",
    seed=42,
    validation_split=0.2,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=32)
# Deal with the two corrupted images
train_dataset = train_dataset.apply(tf.data.experimental.ignore_errors())
validation_dataset = validation_dataset.apply(tf.data.experimental.ignore_errors())
print("done!", flush=True)

#----------------------------
# Train the model.

history = model.fit(
    train_dataset,
    callbacks=[early_stopping, save_best, reduce_lr],
    epochs=50,
#    verbose=2,  # No progress bar; good for background jobs.
    validation_data=validation_dataset)

#---------------------------------------
# Save the model if not checkpointing.


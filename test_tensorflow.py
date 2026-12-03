
import tensorflow as tf

print("TensorFlow Version:", tf.__version__)

print("Available devices:", tf.config.list_physical_devices())

print("GPU:", tf.config.list_physical_devices('GPU'))

print("Installation successful!")

import tensorflow as tf
import numpy as np

print("Загружаем MobileNetV2...")
model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=True,
    weights='imagenet'
)

print("Конвертируем в TFLite без квантизации...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open('mobilenet_v2.tflite', 'wb') as f:
    f.write(tflite_model)
    
print(f"✓ Модель сохранена: mobilenet_v2.tflite ({len(tflite_model) / 1024 / 1024:.1f} MB)")

print("\nКонвертируем с INT8 квантизацией...")

def representative_dataset():
    for _ in range(100):
        data = np.random.rand(1, 224, 224, 3).astype(np.float32)
        yield [data]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8

tflite_quant_model = converter.convert()

with open('mobilenet_v2_quant.tflite', 'wb') as f:
    f.write(tflite_quant_model)

print(f"✓ Квантизованная модель: mobilenet_v2_quant.tflite ({len(tflite_quant_model) / 1024 / 1024:.1f} MB)")
print(f"\nСжатие: {len(tflite_model) / len(tflite_quant_model):.1f}x")

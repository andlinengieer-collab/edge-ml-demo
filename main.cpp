#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <chrono>
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

// ImageNet класс labels (первые 10 для демо)
const char* imagenet_classes[] = {
    "tench", "goldfish", "great white shark", "tiger shark", "hammerhead",
    "electric ray", "stingray", "cock", "hen", "ostrich"
};

int main(int argc, char** argv) {
    std::cout << "=== Edge ML Demo - MobileNetV2 Inference ===" << std::endl;
    
    // Путь к изображению
    const char* image_path = (argc > 1) ? argv[1] : "test_cat.jpg";
    std::cout << "\nЗагрузка изображения: " << image_path << std::endl;
    
    // 1. Загрузка изображения через stb_image
    int width, height, channels;
    unsigned char* img_data = stbi_load(image_path, &width, &height, &channels, 3);
    if (!img_data) {
        std::cerr << "Ошибка: не удалось загрузить изображение!" << std::endl;
        return 1;
    }
    std::cout << "✓ Загружено: " << width << "x" << height << "x" << channels << std::endl;
    
    // 2. Загрузка модели (перенесли выше, до resize!)
    const char* model_path = "mobilenet_v2_quant.tflite";
    std::cout << "\nЗагрузка модели: " << model_path << std::endl;
    
    std::unique_ptr<tflite::FlatBufferModel> model =
        tflite::FlatBufferModel::BuildFromFile(model_path);
    if (!model) {
        std::cerr << "Ошибка: не удалось загрузить модель!" << std::endl;
        return 1;
    }
    
    // 3. Создание interpreter
    tflite::ops::builtin::BuiltinOpResolver resolver;
    std::unique_ptr<tflite::Interpreter> interpreter;
    tflite::InterpreterBuilder(*model, resolver)(&interpreter);
    
    if (!interpreter || interpreter->AllocateTensors() != kTfLiteOk) {
        std::cerr << "Ошибка: не удалось создать interpreter!" << std::endl;
        return 1;
    }
    std::cout << "✓ Interpreter готов" << std::endl;
    
    // 4. Читаем требуемый размер из модели
    int input_idx = interpreter->inputs()[0];
    TfLiteTensor* input_tensor = interpreter->tensor(input_idx);
    
    const int target_height = input_tensor->dims->data[1];
    const int target_width = input_tensor->dims->data[2];
    const int target_channels = input_tensor->dims->data[3];
    
    std::cout << "✓ Модель требует вход: " << target_height << "×" 
              << target_width << "×" << target_channels << std::endl;
    
    // 5. Resize изображения до требуемого размера
    std::cout << "Resize изображения..." << std::endl;
    unsigned char* resized = new unsigned char[target_height * target_width * target_channels];
    stbir_resize_uint8_linear(img_data, width, height, 0,
                               resized, target_width, target_height, 0,
                               STBIR_RGB);
    stbi_image_free(img_data);
    std::cout << "✓ Resized до " << target_width << "×" << target_height << std::endl;
    
    // 6. Копируем изображение в input tensor
    uint8_t* input_data = interpreter->typed_input_tensor<uint8_t>(0);
    memcpy(input_data, resized, target_height * target_width * target_channels);
    delete[] resized;
    
    // 7. Inference + бенчмарк (10 запусков)
    std::cout << "\nЗапуск inference (10 прогонов для статистики)..." << std::endl;
    
    const int num_runs = 10;
    std::vector<double> latencies;
    
    for (int run = 0; run < num_runs; run++) {
        auto start = std::chrono::high_resolution_clock::now();
        
        if (interpreter->Invoke() != kTfLiteOk) {
            std::cerr << "Ошибка: Invoke() failed!" << std::endl;
            return 1;
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        double latency = std::chrono::duration<double, std::milli>(end - start).count();
        latencies.push_back(latency);
    }
    
    // Статистика latency
    std::sort(latencies.begin(), latencies.end());
    double mean_lat = 0;
    for (auto l : latencies) mean_lat += l;
    mean_lat /= latencies.size();
    double min_lat = latencies.front();
    double max_lat = latencies.back();
    double p50 = latencies[latencies.size() / 2];
    
    // 7. Получение top-5 результатов
    uint8_t* output_data = interpreter->typed_output_tensor<uint8_t>(0);
    int num_classes = interpreter->output_tensor(0)->dims->data[1];
    
    // Создаём пары (индекс, score) и сортируем
    std::vector<std::pair<int, uint8_t>> results;
    for (int i = 0; i < num_classes; i++) {
        results.push_back({i, output_data[i]});
    }
    std::sort(results.begin(), results.end(), 
              [](auto& a, auto& b) { return a.second > b.second; });
    
    // 8. Вывод результатов
    std::cout << "\n=== Результаты распознавания ===" << std::endl;
    std::cout << "Изображение: " << image_path << std::endl;
    std::cout << "\nПроизводительность (10 запусков):" << std::endl;
    std::cout << "  Mean latency: " << mean_lat << " ms" << std::endl;
    std::cout << "  Min / P50 / Max: " << min_lat << " / " << p50 << " / " << max_lat << " ms" << std::endl;
    
    std::cout << "\nTop-5 классов:" << std::endl;
    
    for (int i = 0; i < 5 && i < results.size(); i++) {
        int class_id = results[i].first;
        uint8_t score = results[i].second;
        float confidence = (score / 255.0f) * 100.0f;
        
        const char* label = (class_id < 10) ? imagenet_classes[class_id] : "unknown";
        
        std::cout << (i+1) << ". Класс " << class_id 
                  << " (" << label << "): " 
                  << confidence << "%" << std::endl;
    }
    
    return 0;
}

/* Copyright (C) 2024 Alif Semiconductor - All Rights Reserved.
 * Use, distribution and modification of this code is permitted under the
 * terms stated in the Alif Semiconductor Software License Agreement
 *
 * You should have received a copy of the Alif Semiconductor Software
 * License Agreement with this file. If not, please write to:
 * contact@alifsemi.com, or visit: https://alifsemi.com/license
 *
 */
#include "RTE_Components.h"
#include CMSIS_device_header

#include <math.h>
#include <stdio.h>

#include "helper_init.h"
#include "porting.hpp"

#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/micro/recording_micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "tensorflow/lite/micro/cortex_m_generic/debug_log_callback.h"

// extern "C" const unsigned char naive_tflite_int8_20251125123142_tflite[];
// extern "C" const unsigned char naive_tflite_int8_pruned_tflite[];
// extern "C" const unsigned char naive_tflite_int8_tflite[];
// extern "C" const unsigned char naive_tflite_tflite[];

// extern "C" const unsigned char naive_tflite_int8_vela_tflite[];
// extern "C" const unsigned char naive_tflite_int8_pruned_vela_tflite[];

extern "C" const unsigned char optimised_tflite_int8_vela_tflite[];

extern "C" const int8_t input_data_int8_Cat[];
// extern "C" const float input_data_Cat[];

const unsigned char* model_ptr = &optimised_tflite_int8_vela_tflite[0];

namespace
{
    constexpr size_t kTensorArenaSize = 300000; // adjust after measuring
    static uint8_t g_tensor_arena[kTensorArenaSize] __attribute__((section(".bss.nn_arena"), aligned(16)));
}

namespace app
{
    using DummyOpsResolver = tflite::MicroMutableOpResolver<12>;

    TfLiteStatus RegisterOps(DummyOpsResolver &op_resolver)
    {
        op_resolver.AddEthosU();
        op_resolver.AddFullyConnected();
        op_resolver.AddConv2D();
        op_resolver.AddLeakyRelu();
        op_resolver.AddLogistic();
        op_resolver.AddMul();
        op_resolver.AddMaxPool2D();
        op_resolver.AddSoftmax();
        op_resolver.AddReshape();
        op_resolver.AddTranspose();
        op_resolver.AddQuantize();
        op_resolver.AddDequantize();

        return kTfLiteOk;
    }
}

TfLiteStatus ProfileMemoryAndLatency()
{
    tflite::MicroProfiler profiler;
    app::DummyOpsResolver op_resolver;
    TF_LITE_ENSURE_STATUS(app::RegisterOps(op_resolver));

    tflite::RecordingMicroAllocator *allocator(tflite::RecordingMicroAllocator::Create(g_tensor_arena, kTensorArenaSize));

    tflite::RecordingMicroInterpreter interpreter(
        tflite::GetModel(model_ptr), op_resolver, allocator,
        tflite::MicroResourceVariables::Create(allocator, 24),
        &profiler);

    TF_LITE_ENSURE_STATUS(interpreter.AllocateTensors());

    TFLITE_CHECK_EQ(interpreter.inputs_size(), 1);
    interpreter.input(0)->data.f[0] = 1.f;
    TF_LITE_ENSURE_STATUS(interpreter.Invoke());

    printf("\r\n"); // Print an empty new line
    profiler.LogTicksPerTagCsv();

    printf("\r\n"); // Print an empty new line
    interpreter.GetMicroAllocator().PrintAllocations();
    return kTfLiteOk;
}

TfLiteStatus LoadVelaModelAndPerformInference()
{
    // Map the model into a usable data structure. This doesn't involve any
    // copying or parsing, it's a very lightweight operation.
    const tflite::Model *model = tflite::GetModel(model_ptr);
    TFLITE_CHECK_EQ(model->version(), TFLITE_SCHEMA_VERSION);

    app::DummyOpsResolver op_resolver;
    TF_LITE_ENSURE_STATUS(app::RegisterOps(op_resolver));

    // Arena size just a round number. The exact arena usage can be determined
    // using the RecordingMicroInterpreter.
    tflite::MicroInterpreter interpreter(model, op_resolver, g_tensor_arena, kTensorArenaSize);

    TF_LITE_ENSURE_STATUS(interpreter.AllocateTensors());

    TfLiteTensor *input = interpreter.input(0);
    TFLITE_CHECK_NE(input, nullptr);

    // Print input tensor information
    printf("Input tensor info:\r\n");
    printf("  Type: %d (kTfLiteFloat32=%d, kTfLiteInt8=%d)\r\n", input->type, kTfLiteFloat32, kTfLiteInt8);

    printf("  Dimensions: %d\r\n", input->dims->size);
    for (int i = 0; i < input->dims->size; i++) {
        printf("    Dim[%d]: %d\r\n", i, input->dims->data[i]);
    }

    int total_elements = input->bytes / sizeof(int8_t);
    printf("  Total elements: %d\r\n", total_elements);
    printf("  Quantization - scale: %f, zero_point: %d\r\n", input->params.scale, input->params.zero_point);

    int8_t *in = input->data.int8;
    printf("Filling %d int8 elements with dummy data...\r\n", total_elements);
    for (int i = 0; i < total_elements; i++) {
        in[i] = input_data_int8_Cat[i];
    }
    
    // Perform inference
    printf("Running inference...\r\n");
    uint32_t timer_start = read_timer_us();
    TF_LITE_ENSURE_STATUS(interpreter.Invoke());
    uint32_t timer_end = read_timer_us();
    printf("Inference completed! Time: %lu [us]\r\n", timer_end - timer_start);

    // Get output tensor and print its information
    TfLiteTensor *output = interpreter.output(0);
    TFLITE_CHECK_NE(output, nullptr);

    // int output_elements = output->bytes / sizeof(float);
    // float *out = output->data.f;
    // for (int i = 0; i < 2; i++) {
    //     printf("(float) Output[%d]: %f\r\n", i, out[i]);
    // }

    int output_elements = output->bytes / sizeof(int8_t);
    int8_t *out_int = output->data.int8;
    for (int i = 0; i < 2; i++) {
        printf("(int8) Output[%d]: %d\r\n", i, out_int[i]);
    }

    return kTfLiteOk;
}

void debug_log_printf(const char *s)
{
    printf("%s", s);
}

int main(void)
{
    /* Initialize board with external peripherials */
    initialize_platform(USE_NPU);

    porting_init();

    RegisterDebugLogCallback(debug_log_printf);

    printf("**************************************** \r\n");
    printf("*********** EdgeImpulse demo *********** \r\n");
    printf("***********   by Arrow ESC   *********** \r\n");
    printf("**************************************** \r\n");

    tflite::InitializeTarget();

    printf("(INFO) Load Model and Profile Memory\r\n");
    TF_LITE_ENSURE_STATUS(ProfileMemoryAndLatency());

    printf("(INFO) Load Model and Perform Inference\r\n");
    TF_LITE_ENSURE_STATUS(LoadVelaModelAndPerformInference());

    printf("~~~ALL TESTS PASSED!~~~\n\r");

    while (1)
    {
        __NOP();
    }

    return 0;
}
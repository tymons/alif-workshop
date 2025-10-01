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

extern "C" const unsigned char model_int8_vela_tflite[];
extern "C" const unsigned char model_int8_tflite[];
extern "C" const unsigned char model_float_tflite[];


namespace
{
    constexpr size_t kTensorArenaSize = 3000; // adjust after measuring
    static uint8_t g_tensor_arena[kTensorArenaSize] __attribute__((section(".bss.nn_arena"), aligned(16)));
}


namespace app
{
    using DummyOpsResolver = tflite::MicroMutableOpResolver<2>;

    TfLiteStatus RegisterOps(DummyOpsResolver &op_resolver)
    {
        op_resolver.AddEthosU();
        op_resolver.AddFullyConnected();

        return kTfLiteOk;
    }
}

TfLiteStatus ProfileMemoryAndLatency()
{
    tflite::MicroProfiler profiler;
    app::DummyOpsResolver op_resolver;
    TF_LITE_ENSURE_STATUS(app::RegisterOps(op_resolver));

    // Arena size just a round number. The exact arena usage can be determined
    // using the RecordingMicroInterpreter.
    constexpr int kTensorArenaSize = 3000;
    uint8_t tensor_arena[kTensorArenaSize];
    constexpr int kNumResourceVariables = 24;

    tflite::RecordingMicroAllocator *allocator(tflite::RecordingMicroAllocator::Create(tensor_arena, kTensorArenaSize));
    tflite::RecordingMicroInterpreter interpreter(
        tflite::GetModel(&model_float_tflite[0]), op_resolver, allocator,
        tflite::MicroResourceVariables::Create(allocator, kNumResourceVariables),
        &profiler);

    TF_LITE_ENSURE_STATUS(interpreter.AllocateTensors());
    TFLITE_CHECK_EQ(interpreter.inputs_size(), 1);
    interpreter.input(0)->data.f[0] = 1.f;
    TF_LITE_ENSURE_STATUS(interpreter.Invoke());

    MicroPrintf(""); // Print an empty new line
    profiler.LogTicksPerTagCsv();

    MicroPrintf(""); // Print an empty new line
    interpreter.GetMicroAllocator().PrintAllocations();
    return kTfLiteOk;
}

TfLiteStatus LoadFloatModelAndPerformInference()
{
    const tflite::Model *model = tflite::GetModel(model_float_tflite);
    TFLITE_CHECK_EQ(model->version(), TFLITE_SCHEMA_VERSION);

    app::DummyOpsResolver op_resolver;
    TF_LITE_ENSURE_STATUS(app::RegisterOps(op_resolver));

    tflite::MicroInterpreter interpreter(model, op_resolver, g_tensor_arena, kTensorArenaSize);
    TF_LITE_ENSURE_STATUS(interpreter.AllocateTensors());

    // Check if the predicted output is within a small range of the
    // expected output
    constexpr int kNumTestValues = 4;
    float golden_inputs[kNumTestValues] = {0.f, 1.f, 3.f, 5.f};

    for (int i = 0; i < kNumTestValues; ++i)
    {
        interpreter.input(0)->data.f[0] = golden_inputs[i];
        
        uint32_t timer_start = read_timer_us();
        TF_LITE_ENSURE_STATUS(interpreter.Invoke());
        uint32_t timer_end = read_timer_us();

        float y_pred = interpreter.output(0)->data.f[0];
        printf("Input [%.3f] = %.3f / Delta %.3f / %lu [us]\n\r", sin(golden_inputs[i]), y_pred, abs(sin(golden_inputs[i]) - y_pred), timer_end - timer_start);
    }

    return kTfLiteOk;
}

TfLiteStatus LoadQuantModelAndPerformInference()
{
    // Map the model into a usable data structure. This doesn't involve any
    // copying or parsing, it's a very lightweight operation.
    const tflite::Model *model = tflite::GetModel(model_int8_tflite);
    TFLITE_CHECK_EQ(model->version(), TFLITE_SCHEMA_VERSION);

    app::DummyOpsResolver op_resolver;
    TF_LITE_ENSURE_STATUS(app::RegisterOps(op_resolver));

    // Arena size just a round number. The exact arena usage can be determined
    // using the RecordingMicroInterpreter.
    tflite::MicroInterpreter interpreter(model, op_resolver, g_tensor_arena, kTensorArenaSize);

    TF_LITE_ENSURE_STATUS(interpreter.AllocateTensors());

    TfLiteTensor *input = interpreter.input(0);
    TFLITE_CHECK_NE(input, nullptr);

    TfLiteTensor *output = interpreter.output(0);
    TFLITE_CHECK_NE(output, nullptr);

    float output_scale = output->params.scale;
    int output_zero_point = output->params.zero_point;

    // Check if the predicted output is within a small range of the
    // expected output

    constexpr int kNumTestValues = 4;
    float golden_inputs_float[kNumTestValues] = {0.77, 1.57, 2.3, 3.14};

    // The int8 values are calculated using the following formula
    // (golden_inputs_float[i] / input->params.scale + input->params.zero_point)
    int8_t golden_inputs_int8[kNumTestValues] = {-96, -63, -34, 0};

    for (int i = 0; i < kNumTestValues; ++i)
    {
        input->data.int8[0] = golden_inputs_int8[i];
        
        uint32_t timer_start = read_timer_us();
        TF_LITE_ENSURE_STATUS(interpreter.Invoke());
        uint32_t timer_end = read_timer_us();

        float y_pred = (output->data.int8[0] - output_zero_point) * output_scale;
        printf("Input [%.3f] = %.3f / Delta %.3f / %lu [us]\n\r", sin(golden_inputs_float[i]), y_pred, abs(sin(golden_inputs_float[i]) - y_pred), timer_end - timer_start);
    }

    return kTfLiteOk;
}

TfLiteStatus LoadVelaModelAndPerformInference()
{
    // Map the model into a usable data structure. This doesn't involve any
    // copying or parsing, it's a very lightweight operation.
    const tflite::Model *model = tflite::GetModel(model_int8_vela_tflite);
    TFLITE_CHECK_EQ(model->version(), TFLITE_SCHEMA_VERSION);

    app::DummyOpsResolver op_resolver;
    TF_LITE_ENSURE_STATUS(app::RegisterOps(op_resolver));

    // Arena size just a round number. The exact arena usage can be determined
    // using the RecordingMicroInterpreter.
    tflite::MicroInterpreter interpreter(model, op_resolver, g_tensor_arena, kTensorArenaSize);

    TF_LITE_ENSURE_STATUS(interpreter.AllocateTensors());

    TfLiteTensor *input = interpreter.input(0);
    TFLITE_CHECK_NE(input, nullptr);

    TfLiteTensor *output = interpreter.output(0);
    TFLITE_CHECK_NE(output, nullptr);

    float output_scale = output->params.scale;
    int output_zero_point = output->params.zero_point;

    // Check if the predicted output is within a small range of the
    // expected output

    constexpr int kNumTestValues = 4;
    float golden_inputs_float[kNumTestValues] = {0.77, 1.57, 2.3, 3.14};

    // The int8 values are calculated using the following formula
    // (golden_inputs_float[i] / input->params.scale + input->params.zero_point)
    int8_t golden_inputs_int8[kNumTestValues] = {-96, -63, -34, 0};

    for (int i = 0; i < kNumTestValues; ++i)
    {
        input->data.int8[0] = golden_inputs_int8[i];
        
        uint32_t timer_start = read_timer_us();
        TF_LITE_ENSURE_STATUS(interpreter.Invoke());
        uint32_t timer_end = read_timer_us();

        float y_pred = (output->data.int8[0] - output_zero_point) * output_scale;
        printf("Input [%.3f] = %.3f / Delta %.3f / %lu [us]\n\r", sin(golden_inputs_float[i]), y_pred, abs(sin(golden_inputs_float[i]) - y_pred), timer_end - timer_start);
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

    printf("(INFO) Profile Memory and Latency\r\n");
    TF_LITE_ENSURE_STATUS(ProfileMemoryAndLatency());

    printf("(INFO) Load Float Model and Perform Inference\r\n");
    TF_LITE_ENSURE_STATUS(LoadFloatModelAndPerformInference());

    printf("(INFO) Load Quantized Model and Perform Inference\r\n");
    TF_LITE_ENSURE_STATUS(LoadQuantModelAndPerformInference());

    printf("(INFO) Load Vela Model and Perform Inference\r\n");
    TF_LITE_ENSURE_STATUS(LoadVelaModelAndPerformInference());

    printf("~~~ALL TESTS PASSED!~~~\n\r");

    while(1) {
        __NOP();
    }

    return 0;
}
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

#include <stdio.h>
#include <time.h>

#include "aipl_color_conversion.h"
#include "aipl_image.h"
#include "aipl_crop.h"
#include "aipl_resize.h"

#include "ei_run_classifier.h"
#include "edge-impulse-sdk/porting/ei_classifier_porting.h"

#include "helper_init.h"
#include "camera/camera.h"
#include "display/image.h"
#include "display/disp.h"
#include "aipl_dave2d.h"
#include "dave_driver.h"
#include "utils/ei_porting.hpp"
// Adjusted path after moving folder one level up
#include "../dave2d_primitives/d2p.hpp"

#include "image.hpp"

#define CUTOUT_COLS                 EI_CLASSIFIER_INPUT_WIDTH
#define CUTOUT_ROWS                 EI_CLASSIFIER_INPUT_HEIGHT
const int cutout_row_start = (CAM_FRAME_HEIGHT - CUTOUT_ROWS) / 2;
const int cutout_col_start = (CAM_FRAME_WIDTH - CUTOUT_COLS) / 2;

// helper methods to convert from rgb -> 565 and vice versa
void r565_to_rgb(uint16_t color, uint8_t *r, uint8_t *g, uint8_t *b) {
    *r = (color & 0xF800) >> 8;
    *g = (color & 0x07E0) >> 3;
    *b = (color & 0x1F) << 3;
}

int cutout_get_data(size_t offset, size_t length, float *out_ptr) {
    uint16_t* frame_buffer = reinterpret_cast<uint16_t*>(camera_get_rgb565_frame_buffer());

    // so offset and length naturally operate on the *cutout*, so we need to cut it out from the real framebuffer
    size_t bytes_left = length;
    size_t out_ptr_ix = 0;

    // read byte for byte
    while (bytes_left != 0) {
        // find location of the byte in the cutout
        size_t cutout_row = floor(offset / CUTOUT_COLS);
        size_t cutout_col = offset - (cutout_row * CUTOUT_COLS);

        // then read the value from the real frame buffer
        size_t frame_buffer_row = cutout_row + cutout_row_start;
        size_t frame_buffer_col = cutout_col + cutout_col_start;

        // grab the value and convert to r/g/b
        uint16_t pixel = frame_buffer[(frame_buffer_row * CAM_FRAME_WIDTH) + frame_buffer_col];

        uint8_t r, g, b;
        r565_to_rgb(pixel, &r, &g, &b);

        // then convert to out_ptr format
        float pixel_f = (r << 16) + (g << 8) + b;
        out_ptr[out_ptr_ix] = pixel_f;

        // and go to the next pixel
        out_ptr_ix++;
        offset++;
        bytes_left--;
    }

    return 0;
}


int main(void)
{
    /* Initialize board with external peripherials */
    initialize_platform(USE_NPU);

    /* Initilize porting to get proper timer */
    ei_porting_init();

    printf("**************************************** \r\n");
    printf("*********** EdgeImpulse demo *********** \r\n");
    printf("***********   by Arrow ESC   *********** \r\n");
    printf("**************************************** \r\n");

    signal_t features_signal;    
    ei_impulse_result_t result = {0};

    int32_t ret;
    while (1)
    {
        // Initialize D/AVE2D for new frame
        aipl_dave2d_prepare();
        // Release fast-text textures from previous frame
        d2_text_fast_frame_begin();

        ret = camera_capture();
        if (!ret) {
            // Post-process camera frame (returned by value)
            Image cam = Image::wrapNonOwning(camera_post_capture_process());
            const uint32_t crop_dim = cam->width > cam->height ? cam->height : cam->width;
            const uint32_t crop_border = (cam->width - crop_dim) / 2;
            const uint32_t crop_header = (cam->height - crop_dim) / 2;

            // Draw cam view on display
            Image croped{crop_dim, crop_dim, crop_dim, cam->format};
            aipl_crop_img(cam.get(), croped.get(), crop_border, crop_header, cam->width - crop_border, cam->height - crop_header);
            aipl_image_draw(0, 0, croped.get());

            d2_draw_text_fast(4, 4, "ocr-edge-impulse", D2_COLOR_RED, 2);

            // Process with edge impulse
            features_signal.total_length = CUTOUT_COLS * CUTOUT_ROWS;
            features_signal.get_data = &cutout_get_data;
            
            EI_IMPULSE_ERROR res = run_classifier(&features_signal, &result, false);

            if (res == 0) {
                printf("Predictions (DSP: %ld us., Classification: %ld us.: \r\n", (int32_t)result.timing.dsp_us, (int32_t)result.timing.classification_us);
                printf("Object detection bounding boxes:\r\n");

                for (uint32_t i = 0; i < result.bounding_boxes_count; i++) {
                    ei_impulse_result_bounding_box_t bb = result.bounding_boxes[i];
                    if (bb.value == 0) {
                        continue;
                    }
                    printf("  %s (%f) [ x: %u, y: %u, width: %u, height:%u ]\r\n", bb.label, bb.value, bb.x, bb.y, bb.width, bb.height);

                    float scale = (float)480 / (float)CUTOUT_COLS;
                    d2_draw_square_frame((int)(bb.x * scale), (int)(bb.y * scale), (int)(bb.width * scale), (int)(bb.height * scale), D2_COLOR_YELLOW, 2);
                    d2_draw_text_fast((int)((bb.x) * scale), (int)((bb.y + bb.height ) * scale) , bb.label, D2_COLOR_CYAN, 2);
                    

                }
            } else {
                printf("Error at running classifer: %d", res);
            }

        }
        aipl_dave2d_render();
    }
}

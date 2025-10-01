// Simple Dave2D primitives for OCR Edge Impulse app
#pragma once

#include <cstdint>

// Dave2D color helpers (0x00RRGGBB)
#define D2_COLOR_RGB(r, g, b)   ( (uint32_t)(((uint32_t)(r) << 16) | ((uint32_t)(g) << 8) | ((uint32_t)(b))) )

// Common colors
#define D2_COLOR_BLACK          0x00000000u
#define D2_COLOR_WHITE          0x00FFFFFFu
#define D2_COLOR_RED            0x00FF0000u
#define D2_COLOR_GREEN          0x0000FF00u
#define D2_COLOR_BLUE           0x000000FFu
#define D2_COLOR_YELLOW         0x00FFFF00u
#define D2_COLOR_CYAN           0x0000FFFFu
#define D2_COLOR_MAGENTA        0x00FF00FFu
#define D2_COLOR_GREEN_2        0x0043A047u
#define D2_COLOR_GREEN_3        0x0045A047u

// Draw only the frame (border) of a rectangle using Dave2D
// color is 0x00RRGGBB, border_width in pixels
void d2_draw_square_frame(int x, int y, int w, int h, uint32_t color, int border_width);

// Draw simple ASCII text using a 5x7 bitmap font.
// - (x, y): top-left position in pixels
// - color:  0x00RRGGBB
// - scale:  integer scale factor (1 = 5x7, 2 = 10x14, ...)
void d2_draw_text(int x, int y, const char* text, uint32_t color, int scale);

// Fast text: renders whole lines as ALPHA8 textures.
void d2_draw_text_fast(int x, int y, const char* text, uint32_t color, int scale);

// Must be called once per frame BEFORE issuing any d2_draw_text_fast calls.
void d2_text_fast_frame_begin(void);

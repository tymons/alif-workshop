#include "RTE_Components.h"
#include CMSIS_device_header

#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>

extern "C" {
#include "aipl_dave2d.h"
#include "dave_driver.h"
#include "display/disp.h"
#include "display/image.h"
#include "aipl_image.h"
}

#include "d2p.hpp"


struct d2p_fast_hold {
    aipl_image_t img;
    uint32_t* clut;
};
static std::vector<d2p_fast_hold> g_fasttext_hold;

// Helpers to keep draws inside the framebuffer
static inline void d2p_set_fullscreen_clip(d2_device* d2)
{
    // Ensure subsequent draws are clipped to screen bounds
    (void)d2_cliprect(d2,
        (d2_border)0,
        (d2_border)0,
        (d2_border)(MY_DISP_HOR_RES - 1),
        (d2_border)(MY_DISP_VER_RES - 1));
}

static inline void d2p_renderbox_clamped(d2_device* d2, int x, int y, int w, int h)
{
    // Intersect with screen bounds to avoid negative coords and overflow
    if (w <= 0 || h <= 0) return;
    int x0 = x;
    int y0 = y;
    int x1 = x + w;
    int y1 = y + h;

    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int)MY_DISP_HOR_RES) x1 = (int)MY_DISP_HOR_RES;
    if (y1 > (int)MY_DISP_VER_RES) y1 = (int)MY_DISP_VER_RES;

    int cw = x1 - x0;
    int ch = y1 - y0;
    if (cw <= 0 || ch <= 0) return;

    (void)d2_renderbox(d2,
        D2_FIX4(x0),
        D2_FIX4(y0),
        (d2_width)(cw << 4),
        (d2_width)(ch << 4));
}

void d2_draw_square_frame(int x, int y, int w, int h, uint32_t color, int border_width)
{
    d2_device* d2 = aipl_dave2d_handle();
    if (!d2 || w <= 0 || h <= 0 || border_width <= 0) return;

    d2p_set_fullscreen_clip(d2);

    (void)d2_setalphamode(d2, d2_am_constant);
    (void)d2_setalpha(d2, 0xFF);
    (void)d2_setfillmode(d2, d2_fm_color);
    (void)d2_setcolor(d2, 0, (d2_color)color);

    d2p_set_fullscreen_clip(d2);

    // Top
    d2p_renderbox_clamped(d2, x, y, w, border_width);
    // Bottom
    d2p_renderbox_clamped(d2, x, y + h - border_width, w, border_width);
    // Left
    d2p_renderbox_clamped(d2, x, y, border_width, h);
    // Right
    d2p_renderbox_clamped(d2, x + w - border_width, y, border_width, h);
}

// --- Simple 5x7 bitmap font and text rendering ---------------------------------

static inline void glyph5x7(char c, uint8_t out[5])
{
    // Default to '?' glyph
    out[0] = 0x22; out[1] = 0x51; out[2] = 0x49; out[3] = 0x45; out[4] = 0x22; // '?'

    switch (c) {
    // Space and punctuation
    case ' ': out[0]=0x00; out[1]=0x00; out[2]=0x00; out[3]=0x00; out[4]=0x00; break;
    case '.': out[0]=0x00; out[1]=0x60; out[2]=0x60; out[3]=0x00; out[4]=0x00; break;
    case ':': out[0]=0x00; out[1]=0x36; out[2]=0x36; out[3]=0x00; out[4]=0x00; break;
    case '-': out[0]=0x08; out[1]=0x08; out[2]=0x08; out[3]=0x08; out[4]=0x08; break;
    case '_': out[0]=0x40; out[1]=0x40; out[2]=0x40; out[3]=0x40; out[4]=0x40; break;
    case '/': out[0]=0x40; out[1]=0x30; out[2]=0x0C; out[3]=0x03; out[4]=0x01; break;
    case '#': out[0]=0x14; out[1]=0x7F; out[2]=0x14; out[3]=0x7F; out[4]=0x14; break;
    case '+': out[0]=0x08; out[1]=0x08; out[2]=0x3E; out[3]=0x08; out[4]=0x08; break;
    case '!': out[0]=0x00; out[1]=0x00; out[2]=0x5F; out[3]=0x00; out[4]=0x00; break;
    case '?': out[0]=0x22; out[1]=0x51; out[2]=0x49; out[3]=0x45; out[4]=0x22; break;
    case '(': out[0]=0x00; out[1]=0x1C; out[2]=0x22; out[3]=0x41; out[4]=0x00; break;
    case ')': out[0]=0x00; out[1]=0x41; out[2]=0x22; out[3]=0x1C; out[4]=0x00; break;
    case ',': out[0]=0x00; out[1]=0x80; out[2]=0x60; out[3]=0x00; out[4]=0x00; break;
    case ';': out[0]=0x00; out[1]=0x56; out[2]=0x36; out[3]=0x00; out[4]=0x00; break;
    case '|': out[0]=0x00; out[1]=0x00; out[2]=0x7F; out[3]=0x00; out[4]=0x00; break;

    // Digits 0-9
    case '0': out[0]=0x3E; out[1]=0x51; out[2]=0x49; out[3]=0x45; out[4]=0x3E; break;
    case '1': out[0]=0x00; out[1]=0x42; out[2]=0x7F; out[3]=0x40; out[4]=0x00; break;
    case '2': out[0]=0x42; out[1]=0x61; out[2]=0x51; out[3]=0x49; out[4]=0x46; break;
    case '3': out[0]=0x21; out[1]=0x41; out[2]=0x45; out[3]=0x4B; out[4]=0x31; break;
    case '4': out[0]=0x18; out[1]=0x14; out[2]=0x12; out[3]=0x7F; out[4]=0x10; break;
    case '5': out[0]=0x27; out[1]=0x45; out[2]=0x45; out[3]=0x45; out[4]=0x39; break;
    case '6': out[0]=0x3C; out[1]=0x4A; out[2]=0x49; out[3]=0x49; out[4]=0x30; break;
    case '7': out[0]=0x01; out[1]=0x71; out[2]=0x09; out[3]=0x05; out[4]=0x03; break;
    case '8': out[0]=0x36; out[1]=0x49; out[2]=0x49; out[3]=0x49; out[4]=0x36; break;
    case '9': out[0]=0x06; out[1]=0x49; out[2]=0x49; out[3]=0x29; out[4]=0x1E; break;

    // Uppercase A-Z
    case 'A': out[0]=0x7E; out[1]=0x11; out[2]=0x11; out[3]=0x11; out[4]=0x7E; break;
    case 'B': out[0]=0x7F; out[1]=0x49; out[2]=0x49; out[3]=0x49; out[4]=0x36; break;
    case 'C': out[0]=0x3E; out[1]=0x41; out[2]=0x41; out[3]=0x41; out[4]=0x22; break;
    case 'D': out[0]=0x7F; out[1]=0x41; out[2]=0x41; out[3]=0x22; out[4]=0x1C; break;
    case 'E': out[0]=0x7F; out[1]=0x49; out[2]=0x49; out[3]=0x49; out[4]=0x41; break;
    case 'F': out[0]=0x7F; out[1]=0x09; out[2]=0x09; out[3]=0x09; out[4]=0x01; break;
    case 'G': out[0]=0x3E; out[1]=0x41; out[2]=0x49; out[3]=0x49; out[4]=0x3A; break;
    case 'H': out[0]=0x7F; out[1]=0x08; out[2]=0x08; out[3]=0x08; out[4]=0x7F; break;
    case 'I': out[0]=0x00; out[1]=0x41; out[2]=0x7F; out[3]=0x41; out[4]=0x00; break;
    case 'J': out[0]=0x20; out[1]=0x40; out[2]=0x41; out[3]=0x3F; out[4]=0x01; break;
    case 'K': out[0]=0x7F; out[1]=0x08; out[2]=0x14; out[3]=0x22; out[4]=0x41; break;
    case 'L': out[0]=0x7F; out[1]=0x40; out[2]=0x40; out[3]=0x40; out[4]=0x40; break;
    case 'M': out[0]=0x7F; out[1]=0x02; out[2]=0x0C; out[3]=0x02; out[4]=0x7F; break;
    case 'N': out[0]=0x7F; out[1]=0x04; out[2]=0x08; out[3]=0x10; out[4]=0x7F; break;
    case 'O': out[0]=0x3E; out[1]=0x41; out[2]=0x41; out[3]=0x41; out[4]=0x3E; break;
    case 'P': out[0]=0x7F; out[1]=0x09; out[2]=0x09; out[3]=0x09; out[4]=0x06; break;
    case 'Q': out[0]=0x3E; out[1]=0x41; out[2]=0x51; out[3]=0x21; out[4]=0x5E; break;
    case 'R': out[0]=0x7F; out[1]=0x09; out[2]=0x19; out[3]=0x29; out[4]=0x46; break;
    case 'S': out[0]=0x46; out[1]=0x49; out[2]=0x49; out[3]=0x49; out[4]=0x31; break;
    case 'T': out[0]=0x01; out[1]=0x01; out[2]=0x7F; out[3]=0x01; out[4]=0x01; break;
    case 'U': out[0]=0x3F; out[1]=0x40; out[2]=0x40; out[3]=0x40; out[4]=0x3F; break;
    case 'V': out[0]=0x1F; out[1]=0x20; out[2]=0x40; out[3]=0x20; out[4]=0x1F; break;
    case 'W': out[0]=0x3F; out[1]=0x40; out[2]=0x38; out[3]=0x40; out[4]=0x3F; break;
    case 'X': out[0]=0x63; out[1]=0x14; out[2]=0x08; out[3]=0x14; out[4]=0x63; break;
    case 'Y': out[0]=0x07; out[1]=0x08; out[2]=0x70; out[3]=0x08; out[4]=0x07; break;
    case 'Z': out[0]=0x61; out[1]=0x51; out[2]=0x49; out[3]=0x45; out[4]=0x43; break;

    // Lowercase a-z
    case 'a': out[0]=0x20; out[1]=0x54; out[2]=0x54; out[3]=0x54; out[4]=0x78; break;
    case 'b': out[0]=0x7F; out[1]=0x48; out[2]=0x44; out[3]=0x44; out[4]=0x38; break;
    case 'c': out[0]=0x38; out[1]=0x44; out[2]=0x44; out[3]=0x44; out[4]=0x20; break;
    case 'd': out[0]=0x38; out[1]=0x44; out[2]=0x44; out[3]=0x48; out[4]=0x7F; break;
    case 'e': out[0]=0x38; out[1]=0x54; out[2]=0x54; out[3]=0x54; out[4]=0x18; break;
    case 'f': out[0]=0x08; out[1]=0x7E; out[2]=0x09; out[3]=0x01; out[4]=0x02; break;
    case 'g': out[0]=0x0C; out[1]=0x52; out[2]=0x52; out[3]=0x52; out[4]=0x3E; break;
    case 'h': out[0]=0x7F; out[1]=0x08; out[2]=0x04; out[3]=0x04; out[4]=0x78; break;
    case 'i': out[0]=0x00; out[1]=0x44; out[2]=0x7D; out[3]=0x40; out[4]=0x00; break;
    case 'j': out[0]=0x20; out[1]=0x40; out[2]=0x44; out[3]=0x3D; out[4]=0x00; break;
    case 'k': out[0]=0x7F; out[1]=0x10; out[2]=0x28; out[3]=0x44; out[4]=0x00; break;
    case 'l': out[0]=0x00; out[1]=0x41; out[2]=0x7F; out[3]=0x40; out[4]=0x00; break;
    case 'm': out[0]=0x7C; out[1]=0x04; out[2]=0x18; out[3]=0x04; out[4]=0x78; break;
    case 'n': out[0]=0x7C; out[1]=0x08; out[2]=0x04; out[3]=0x04; out[4]=0x78; break;
    case 'o': out[0]=0x38; out[1]=0x44; out[2]=0x44; out[3]=0x44; out[4]=0x38; break;
    case 'p': out[0]=0x7C; out[1]=0x14; out[2]=0x14; out[3]=0x14; out[4]=0x08; break;
    case 'q': out[0]=0x08; out[1]=0x14; out[2]=0x14; out[3]=0x14; out[4]=0x7C; break;
    case 'r': out[0]=0x7C; out[1]=0x08; out[2]=0x04; out[3]=0x04; out[4]=0x08; break;
    case 's': out[0]=0x48; out[1]=0x54; out[2]=0x54; out[3]=0x54; out[4]=0x20; break;
    case 't': out[0]=0x04; out[1]=0x3F; out[2]=0x44; out[3]=0x40; out[4]=0x20; break;
    case 'u': out[0]=0x3C; out[1]=0x40; out[2]=0x40; out[3]=0x20; out[4]=0x7C; break;
    case 'v': out[0]=0x1C; out[1]=0x20; out[2]=0x40; out[3]=0x20; out[4]=0x1C; break;
    case 'w': out[0]=0x3C; out[1]=0x40; out[2]=0x30; out[3]=0x40; out[4]=0x3C; break;
    case 'x': out[0]=0x44; out[1]=0x28; out[2]=0x10; out[3]=0x28; out[4]=0x44; break;
    case 'y': out[0]=0x0C; out[1]=0x50; out[2]=0x50; out[3]=0x50; out[4]=0x3C; break;
    case 'z': out[0]=0x44; out[1]=0x64; out[2]=0x54; out[3]=0x4C; out[4]=0x44; break;
    default: break;
    }
}

void d2_draw_text(int x, int y, const char* text, uint32_t color, int scale)
{
    if (!text || scale <= 0) return;
    d2_device* d2 = aipl_dave2d_handle();
    if (!d2) return;

    const int font_w = 5;
    const int font_h = 7;
    const int spacing = 1; // 1 column/row spacing
    const int advance = (font_w + spacing) * scale;
    const int line_h = (font_h + spacing) * scale;

    (void)d2_setalphamode(d2, d2_am_constant);
    (void)d2_setalpha(d2, 0xFF);
    (void)d2_setfillmode(d2, d2_fm_color);
    (void)d2_setcolor(d2, 0, (d2_color)color);

    int cx = x;
    int cy = y;

    for (const char* p = text; *p; ++p) {
        if (*p == '\n') { cx = x; cy += line_h; continue; }

        uint8_t g[5];
        glyph5x7(*p, g);

        // Draw horizontal runs
        for (int row = 0; row < font_h; ++row) {
            int col = 0;
            while (col < font_w) {
                // skip zeros
                while (col < font_w && !(g[col] & (1u << row))) col++;
                if (col >= font_w) break;
                int start = col;
                while (col < font_w && (g[col] & (1u << row))) col++;

                int run_px = (col - start) * scale;
                d2p_renderbox_clamped(d2,
                    cx + start * scale,
                    cy + row * scale,
                    run_px,
                    scale);
            }
        }

        cx += advance;
    }
}

static inline uint32_t d2p_argb_from_rgb(uint32_t rgb, uint8_t a)
{
    // rgb expected as 0x00RRGGBB, return 0xAARRGGBB
    return ((uint32_t)a << 24) | (rgb & 0x00FFFFFFu);
}

static void d2p_draw_text_line_fast(int x, int y, const char* begin, const char* end, uint32_t color, int scale)
{
    if (!begin || begin == end || scale <= 0) return;

    // Compute line length
    int n = 0; for (const char* p = begin; p < end; ++p) n++;
    if (n <= 0) return;

    const int font_w = 5;
    const int font_h = 7;
    const int spacing = 1;
    const int advance = (font_w + spacing) * scale;

    // Pixel width of the line without trailing spacing
    int line_w = (n * (font_w + spacing) - spacing) * scale;
    int line_h = font_h * scale;
    if (line_w <= 0 || line_h <= 0) return;

    // Create ARGB8888 image buffer
    aipl_image_t img{};
    if (aipl_image_create(&img, (uint32_t)line_w, (uint32_t)line_w, (uint32_t)line_h, AIPL_COLOR_ARGB8888) != 0) {
        return;
    }

    // Clear to transparent
    memset(img.data, 0x00, (size_t)img.pitch * img.height * 4u);

    // Rasterize glyphs into ARGB buffer (A=255 for ink)
    const uint32_t argb = 0xFF000000u | (color & 0x00FFFFFFu);
    int cx = 0; // current x in pixels
    for (const char* p = begin; p < end; ++p) {
        uint8_t g[5];
        glyph5x7(*p, g);

        for (int row = 0; row < font_h; ++row) {
            // Build horizontal runs for this glyph row
            int col = 0;
            while (col < font_w) {
                while (col < font_w && !(g[col] & (1u << row))) col++;
                if (col >= font_w) break;
                int start = col;
                while (col < font_w && (g[col] & (1u << row))) col++;

                int run_px = (col - start) * scale;
                int x0 = cx + start * scale;
                // Write 'scale' rows for vertical scaling
                for (int v = 0; v < scale; ++v) {
                    uint32_t* dst = (uint32_t*)img.data + (row * scale + v) * img.pitch + x0;
                    for (int k = 0; k < run_px; ++k) dst[k] = argb;
                }
            }
        }

        cx += advance;
    }

    // Clamp to screen bounds by cropping the image window if needed
    int x0 = x;
    int y0 = y;
    int iw = (int)img.width;
    int ih = (int)img.height;

    int crop_l = x0 < 0 ? -x0 : 0;
    int crop_t = y0 < 0 ? -y0 : 0;
    int crop_r = (x0 + iw > (int)MY_DISP_HOR_RES) ? (x0 + iw - (int)MY_DISP_HOR_RES) : 0;
    int crop_b = (y0 + ih > (int)MY_DISP_VER_RES) ? (y0 + ih - (int)MY_DISP_VER_RES) : 0;

    int dw = iw - crop_l - crop_r;
    int dh = ih - crop_t - crop_b;
    if (dw > 0 && dh > 0) {
        // Adjust pointer and dimensions for cropped draw
        uint8_t* base = (uint8_t*)img.data;
        base += (size_t)crop_t * img.pitch + crop_l;

        aipl_image_t sub = img;
        sub.data = base;
        sub.width = (uint32_t)dw;
        sub.height = (uint32_t)dh;

        // Draw using ARGB8888 texturing
        aipl_image_draw((uint32_t)(x0 + crop_l), (uint32_t)(y0 + crop_t), &sub);
    }

    // Defer free until next frame to keep texture alive for Dave2D
    g_fasttext_hold.push_back({img, nullptr});
}

void d2_draw_text_fast(int x, int y, const char* text, uint32_t color, int scale)
{
    if (!text || scale <= 0) return;
    d2_device* d2 = aipl_dave2d_handle();
    if (!d2) return;

    // Global fullscreen clip
    d2p_set_fullscreen_clip(d2);

    // Split by newlines and render line-by-line
    const char* line_start = text;
    const char* p = text;
    int cy = y;
    const int line_h = 7 * scale; // exact glyph height; spacing handled by caller if needed
    while (true) {
        if (*p == '\0' || *p == '\n') {
            d2p_draw_text_line_fast(x, cy, line_start, p, color, scale);
            if (*p == '\0') break;
            line_start = p + 1;
            cy += line_h + scale; // add 1px gap scaled between lines
        }
        ++p;
    }
}

void d2_text_fast_frame_begin(void)
{
    // Free all held ALPHA8 images from previous frame
    for (auto &h : g_fasttext_hold) {
        aipl_image_destroy(&h.img);
        free(h.clut);
    }
    g_fasttext_hold.clear();
}

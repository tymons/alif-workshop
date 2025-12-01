#pragma once
extern "C" {
    // Alif Image Processing Library
    #include "aipl_image.h"
}
#include <cstdint>

class Image {
public:
    Image(uint32_t w, uint32_t h, uint32_t stride, aipl_color_format_t fmt) {
         aipl_image_create(&img_, stride, w, h, fmt); 
    }
    // Non-owning wrap of an existing aipl_image_t (no destroy)
    static Image wrapNonOwning(aipl_image_t existing) {
        Image i;
        i.img_ = existing;
        i.owns_ = false;
        return i;
    }
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    Image(Image&& other) noexcept {
        img_ = other.img_;
        owns_ = other.owns_;
        other.owns_ = false;
    }
    Image& operator=(Image&& other) noexcept {
        if (this != &other) {
            destroy();
            img_ = other.img_;
            owns_ = other.owns_;
            other.owns_ = false;
        }
        return *this;
    }
    ~Image() { destroy(); }

    aipl_image_t* get() { return &img_; }
    const aipl_image_t* get() const { return &img_; }
    aipl_image_t* operator->() { return &img_; }
    aipl_image_t& operator*() { return img_; }

private:
    Image() = default;
    void destroy() {
        if (owns_) {
            aipl_image_destroy(&img_);
        }
    }
    aipl_image_t img_{};
    bool owns_{true};
};
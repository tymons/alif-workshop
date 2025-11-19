#include <string>
#include <cstddef>

#include "utils.hpp"

namespace utils {
    const char ENG_CHARS[] = "0123456789abcdefghijklmnopqrstuvwxyz";
    const size_t vocab_size = 37; // with blank token

    std::string postprocess_output(const float* output_data, size_t output_size) {
        const size_t sequence_length = 8;
        const size_t batch_size = 1;

        std::string result;

        int prev_label = -1;
        for (size_t seq_idx = 0; seq_idx < sequence_length; ++seq_idx) {
            // Model output is [batch, sequence, vocab] = [1, 8, 37]
            // Index for [0, seq_idx, vocab_idx] is: seq_idx * vocab_size + vocab_idx
            
            float max_val = output_data[seq_idx * vocab_size];
            int max_idx = 0;
            
            for (size_t vocab_idx = 1; vocab_idx < vocab_size; ++vocab_idx) {
                float val = output_data[seq_idx * vocab_size + vocab_idx];
                if (val > max_val) {
                    max_val = val;
                    max_idx = vocab_idx;
                }
            }
            
            // Greedy decoder: skip blanks (index 0) and duplicates
            // Characters start at index 1, so subtract 1 to map to ENG_CHARS array
            if (max_idx > 0 && max_idx != prev_label) {
                result += ENG_CHARS[max_idx - 1];
            }
            prev_label = max_idx;
        }

        return result;
    }
}
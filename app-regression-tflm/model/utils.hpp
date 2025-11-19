#ifndef UTILS_HPP
#define UTILS_HPP

#include <cstdint>
#include <string>

namespace utils {

/**
 * @brief Post-process the model output
 * @param output Pointer to the output tensor data
 * @param output_size Size of the output tensor
 * @return Processed result
 */
std::string postprocess_output(const float* output, size_t output_size);

} // namespace utils

#endif // UTILS_HPP
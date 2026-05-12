#pragma once

#include <algorithm>
#include <numeric>
#include <thread>
#include <chrono>
#include <opencv2/opencv.hpp>
#include "data_types.hpp"
// Utility functions
//1. Clamp function to restrict a value within a specified range
//2. Function to compute the product of elements in a vector
//3. Letterbox function to resize and pad an image while maintaining aspect ratio
//4. Non-Maximum Suppression (NMS) function to filter overlapping bounding boxes
//5. Function to draw pose estimation results on an image
namespace utils {
    template <typename T>
    typename std::enable_if<std::is_arithmetic<T>::value, T>::type
    inline clamp(const T &value, const T &low, const T &high)
    {
        T validLow  = low  < high ? low  : high;
        T validHigh = high > low  ? high : low;
        if (value < validLow)  return validLow;
        if (value > validHigh) return validHigh;
        return value;
    }
    size_t vectorProduct(const std::vector<int64_t> &v)
    {
        return std::accumulate(v.begin(), v.end(), 1ull, std::multiplies<size_t>());
    }
    inline void letterBox(const cv::Mat& image, cv::Mat& outImage,
                        const cv::Size& newShape,
                        const cv::Scalar& color = cv::Scalar(114, 114, 114),
                        bool auto_ = true,
                        bool scaleFill = false,
                        bool scaleUp = true,
                        int stride = 32) {
        // Calculate the scaling ratio to fit the image within the new shape
        float ratio = std::min(static_cast<float>(newShape.height) / image.rows,
                            static_cast<float>(newShape.width) / image.cols);

        // Prevent scaling up if not allowed
        if (!scaleUp) {
            ratio = std::min(ratio, 1.0f);
        }

        // Calculate new dimensions after scaling
        int newUnpadW = static_cast<int>(std::round(image.cols * ratio));
        int newUnpadH = static_cast<int>(std::round(image.rows * ratio));

        // Calculate padding needed to reach the desired shape
        int dw = newShape.width - newUnpadW;
        int dh = newShape.height - newUnpadH;

        if (auto_) {
            // Ensure padding is a multiple of stride for model compatibility
            dw = (dw % stride) / 2;
            dh = (dh % stride) / 2;
        } else if (scaleFill) {
            // Scale to fill without maintaining aspect ratio
            newUnpadW = newShape.width;
            newUnpadH = newShape.height;
            ratio = std::min(static_cast<float>(newShape.width) / image.cols,
                            static_cast<float>(newShape.height) / image.rows);
            dw = 0;
            dh = 0;
        } else {
            // Evenly distribute padding on both sides
            // Calculate separate padding for left/right and top/bottom to handle odd padding
            int padLeft = dw / 2;
            int padRight = dw - padLeft;
            int padTop = dh / 2;
            int padBottom = dh - padTop;

            // Resize the image if the new dimensions differ
            if (image.cols != newUnpadW || image.rows != newUnpadH) {
                cv::resize(image, outImage, cv::Size(newUnpadW, newUnpadH), 0, 0, cv::INTER_LINEAR);
            } else {
                // Avoid unnecessary copying if dimensions are the same
                outImage = image;
            }

            // Apply padding to reach the desired shape
            cv::copyMakeBorder(outImage, outImage, padTop, padBottom, padLeft, padRight, cv::BORDER_CONSTANT, color);
            return; // Exit early since padding is already applied
        }

        // Resize the image if the new dimensions differ
        if (image.cols != newUnpadW || image.rows != newUnpadH) {
            cv::resize(image, outImage, cv::Size(newUnpadW, newUnpadH), 0, 0, cv::INTER_LINEAR);
        } else {
            // Avoid unnecessary copying if dimensions are the same
            outImage = image;
        }

        // Calculate separate padding for left/right and top/bottom to handle odd padding
        int padLeft = dw / 2;
        int padRight = dw - padLeft;
        int padTop = dh / 2;
        int padBottom = dh - padTop;

        // Apply padding to reach the desired shape
        cv::copyMakeBorder(outImage, outImage, padTop, padBottom, padLeft, padRight, cv::BORDER_CONSTANT, color);
    }
        void NMSBoxes(const std::vector<BoundingBox>& boundingBoxes,
                const std::vector<float>& scores,
                float scoreThreshold,
                float nmsThreshold,
                std::vector<int>& indices)
    {
        indices.clear();

        const size_t numBoxes = boundingBoxes.size();
        if (numBoxes == 0) {
            // DEBUG_PRINT("No bounding boxes to process in NMS");
            std::cerr << "No bounding boxes to process in NMS" << std::endl;
            return;
        }

        // Step 1: Filter out boxes with scores below the threshold
        // and create a list of indices sorted by descending scores
        std::vector<int> sortedIndices;
        sortedIndices.reserve(numBoxes);
        for (size_t i = 0; i < numBoxes; ++i) {
            if (scores[i] >= scoreThreshold) {
                sortedIndices.push_back(static_cast<int>(i));
            }
        }

        // If no boxes remain after thresholding
        if (sortedIndices.empty()) {
            // DEBUG_PRINT("No bounding boxes above score threshold");
            std::cerr<< "No bounding boxes above score threshold" << std::endl;
            return;
        }

        // Sort the indices based on scores in descending order
        std::sort(sortedIndices.begin(), sortedIndices.end(),
                [&scores](int idx1, int idx2) {
                    return scores[idx1] > scores[idx2];
                });

        // Step 2: Precompute the areas of all boxes
        std::vector<float> areas(numBoxes, 0.0f);
        for (size_t i = 0; i < numBoxes; ++i) {
            areas[i] = boundingBoxes[i].width * boundingBoxes[i].height;
        }

        // Step 3: Suppression mask to mark boxes that are suppressed
        std::vector<bool> suppressed(numBoxes, false);

        // Step 4: Iterate through the sorted list and suppress boxes with high IoU
        for (size_t i = 0; i < sortedIndices.size(); ++i) {
            int currentIdx = sortedIndices[i];
            if (suppressed[currentIdx]) {
                continue;
            }

            // Select the current box as a valid detection
            indices.push_back(currentIdx);

            const BoundingBox& currentBox = boundingBoxes[currentIdx];
            const float x1_max = currentBox.x;
            const float y1_max = currentBox.y;
            const float x2_max = currentBox.x + currentBox.width;
            const float y2_max = currentBox.y + currentBox.height;
            const float area_current = areas[currentIdx];

            // Compare IoU of the current box with the rest
            for (size_t j = i + 1; j < sortedIndices.size(); ++j) {
                int compareIdx = sortedIndices[j];
                if (suppressed[compareIdx]) {
                    continue;
                }

                const BoundingBox& compareBox = boundingBoxes[compareIdx];
                const float x1 = std::max(x1_max, static_cast<float>(compareBox.x));
                const float y1 = std::max(y1_max, static_cast<float>(compareBox.y));
                const float x2 = std::min(x2_max, static_cast<float>(compareBox.x + compareBox.width));
                const float y2 = std::min(y2_max, static_cast<float>(compareBox.y + compareBox.height));

                const float interWidth = x2 - x1;
                const float interHeight = y2 - y1;

                if (interWidth <= 0 || interHeight <= 0) {
                    continue;
                }

                const float intersection = interWidth * interHeight;
                const float unionArea = area_current + areas[compareIdx] - intersection;
                const float iou = (unionArea > 0.0f) ? (intersection / unionArea) : 0.0f;

                if (iou > nmsThreshold) {
                    suppressed[compareIdx] = true;
                }
            }
        }

        // DEBUG_PRINT("NMS completed with " + std::to_string(indices.size()) + " indices remaining");
        // std::cerr << "NMS completed with " << indices.size() << " indices remaining" << std::endl;
    }

    inline void drawPoseEstimation(cv::Mat &image,
        const std::vector<Detection> &detections,
        float confidenceThreshold = 0.5,
        float kptThreshold = 0.5)
    {
        // Calculate dynamic sizes based on image dimensions
        const int min_dim = std::min(image.rows, image.cols);
        const float scale_factor = min_dim / 1280.0f;  // Reference 1280px size
    
        // Dynamic sizing parameters
        const int line_thickness  = std::max(1, static_cast<int>(2 * scale_factor));
        const int kpt_radius      = std::max(2, static_cast<int>(4 * scale_factor));
        const float font_scale    = 0.5f * scale_factor;
        const int text_thickness  = std::max(1, static_cast<int>(1 * scale_factor));
        const int text_offset     = static_cast<int>(10 * scale_factor);
    
        // Define the Ultralytics pose palette (BGR format)
        // Original RGB values: [255,128,0], [255,153,51], [255,178,102], [230,230,0], [255,153,255],
        // [153,204,255], [255,102,255], [255,51,255], [102,178,255], [51,153,255],
        // [255,153,153], [255,102,102], [255,51,51], [153,255,153], [102,255,102],
        // [51,255,51], [0,255,0], [0,0,255], [255,0,0], [255,255,255]
        // Converted to BGR:
        static const std::vector<cv::Scalar> pose_palette = {
            cv::Scalar(0,128,255),    // 0
            cv::Scalar(51,153,255),   // 1
            cv::Scalar(102,178,255),  // 2
            cv::Scalar(0,230,230),    // 3
            cv::Scalar(255,153,255),  // 4
            cv::Scalar(255,204,153),  // 5
            cv::Scalar(255,102,255),  // 6
            cv::Scalar(255,51,255),   // 7
            cv::Scalar(255,178,102),  // 8
            cv::Scalar(255,153,51),   // 9
            cv::Scalar(153,153,255),  // 10
            cv::Scalar(102,102,255),  // 11
            cv::Scalar(51,51,255),    // 12
            cv::Scalar(153,255,153),  // 13
            cv::Scalar(102,255,102),  // 14
            cv::Scalar(51,255,51),    // 15
            cv::Scalar(0,255,0),      // 16
            cv::Scalar(255,0,0),      // 17
            cv::Scalar(0,0,255),      // 18
            cv::Scalar(255,255,255)   // 19
        };
    
        // Define per-keypoint color indices (for keypoints 0 to 16)
        static const std::vector<int> kpt_color_indices = {16,16,16,16,16,0,0,0,0,0,0,9,9,9,9,9,9};
        // Define per-limb color indices for each skeleton connection.
        // Make sure the number of entries here matches the number of pairs in POSE_SKELETON.
        static const std::vector<int> limb_color_indices = {9,9,9,9,7,7,7,0,0,0,0,0,16,16,16,16,16,16,16};
    
        // Loop through each detection
        for (const auto& detection : detections) {
            if (detection.conf < confidenceThreshold)
                continue;
    
            // Draw bounding box (optional – remove if you prefer only pose visualization)
            const auto& box = detection.box;
            cv::rectangle(image,
                cv::Point(box.x, box.y),
                cv::Point(box.x + box.width, box.y + box.height),
                cv::Scalar(0, 255, 0), // You can change the box color if desired
                line_thickness);
    
            // Prepare a vector to hold keypoint positions and validity flags.
            const size_t numKpts = detection.keypoints.size();
            std::vector<cv::Point> kpt_points(numKpts, cv::Point(-1, -1));
            std::vector<bool> valid(numKpts, false);
    
            // Draw keypoints using the corresponding palette colors
            for (size_t i = 0; i < numKpts; i++) {
                if (detection.keypoints[i].confidence >= kptThreshold) {
                    int x = std::round(detection.keypoints[i].x);
                    int y = std::round(detection.keypoints[i].y);
                    kpt_points[i] = cv::Point(x, y);
                    valid[i] = true;
                    int color_index = (i < kpt_color_indices.size()) ? kpt_color_indices[i] : 0;
                    cv::circle(image, cv::Point(x, y), kpt_radius, pose_palette[color_index], -1, cv::LINE_AA);
                }
            }
    
            // Draw skeleton connections based on a predefined POSE_SKELETON (vector of pairs)
            // Make sure that POSE_SKELETON is defined with 0-indexed keypoint indices.
            for (size_t j = 0; j < POSE_SKELETON.size(); j++) {
                auto [src, dst] = POSE_SKELETON[j];
                if (src < numKpts && dst < numKpts && valid[src] && valid[dst]) {
                    // Use the corresponding limb color from the palette
                    int limb_color_index = (j < limb_color_indices.size()) ? limb_color_indices[j] : 0;
                    cv::line(image, kpt_points[src], kpt_points[dst],
                             pose_palette[limb_color_index],
                             line_thickness, cv::LINE_AA);
                }
            }
    
            // (Optional) Add text labels such as confidence scores here if desired.
        }
    }
}
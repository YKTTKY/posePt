#ifndef POSE_ESTIMATOR_H
#define POSE_ESTIMATOR_H
#include <vector>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include "data_types.hpp"

class PoseEstimator {
    public:
        PoseEstimator(const std::string &modelPath, const std::string &labelPath, bool useGPU = false);
        std::vector<Detection> detect( const cv::Mat &image, float confThreshold = 0.4f, float iouThreshold = 0.5f);
        void drawBoundingBox(cv::Mat &image, const std::vector<Detection> & detections) const;
    private :
        Ort::Env env{nullptr};                      // Onnx Runtime Envrionment
        Ort::SessionOptions sessionOptions{nullptr};// Session Options for Onnx Runtime
        Ort::Session session{nullptr};              // Onnx Runtime session for inference
        bool isDynamicInputShape{};                 // Flag indicating if input shape is dynamic
        cv::Size inputImageShape;                   // Expected input image shape for the model

        std::vector<Ort::AllocatedStringPtr> inputNodeNameAllocatedStrings; 
        std::vector<const char *> inputNames;
        std::vector<Ort::AllocatedStringPtr> outputNodeNameAllocatedStrings;
        std::vector<const char *> outputNames;

        size_t numInputNodes, numOutputNodes;

        cv::Mat preprocess(const cv::Mat &image, float *&blobPtr, std::vector<int64_t> &inputTensorShape);
        std::vector<Detection> postprocess(const cv::Size &originalImageSize,
                                           const cv::Size &resizedImageSize,
                                           const std::vector<Ort::Value> &outputTensors,
                                           float confThreshold,
                                           float iouThreshold);
};

#endif // POSE_ESTIMATOR_H
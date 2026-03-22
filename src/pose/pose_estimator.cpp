#include <thread>
#include <onnxruntime_cxx_api.h>
#include <onnxruntime/core/providers/coreml/coreml_provider_factory.h>
#include <opencv2/opencv.hpp>
#include "utils.hpp"
#include "pose/pose_estimator.h"

PoseEstimator::PoseEstimator(const std::string &modelPath, const std::string &labelPath, bool useGPU)
{
    env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "PoseEstimator");
    sessionOptions = Ort::SessionOptions();

    // Set number of intra-op threads for parallelism
    sessionOptions.SetIntraOpNumThreads(std::min(6, static_cast<int>(std::thread::hardware_concurrency())));
    sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    // CUDA | CPU
    // // Retrieve available execution providers (e.g., CPU, CUDA)
    // std::vector<std::string> availableProviders = Ort::GetAvailableProviders();
    // auto cudaAvailable = std::find(availableProviders.begin(), availableProviders.end(), "CUDAExecutionProvider");
    // OrtCUDAProviderOptions cudaOption;

    // // Configure session options based on whether GPU is to be used and available
    // if (useGPU && cudaAvailable != availableProviders.end()) {
    //     std::cout << "Inference device: GPU" << std::endl;
    //     sessionOptions.AppendExecutionProvider_CUDA(cudaOption); // Append CUDA execution provider
    // } else {
    //     if (useGPU) {
    //         std::cout << "GPU is not supported by your ONNXRuntime build. Fallback to CPU." << std::endl;
    //     }
    //     std::cout << "Inference device: CPU" << std::endl;
    // }
    // Apple Silicon CoreML:
    std::vector<std::string> available_providers = Ort::GetAvailableProviders();
    for (const auto &p : available_providers)
    {
        std::cout << "Available EP:" << p << "\n";
    }
    bool use_coreml = useGPU;
    bool coreml_available = std::find(available_providers.begin(), available_providers.end(), "CoreMLExecutionProvider") != available_providers.end();

    if (use_coreml && coreml_available)
    {
        std::cout << "Using CoreML Execution Provider (ANE/GPU/CPU fallback) \n";
        std::unordered_map<std::string, std::string> coreml_options;
        // Useful common options (see full list below)
        coreml_options["MLComputeUnits"] = "ALL";              // CPU+GPU+ANE (default), or "CPU_AND_GPU", "CPU_ONLY", "ANE_ONLY"
        coreml_options["EnableOnSubgraphs"] = "1";             // Try to put as much as possible on CoreML (default 1)
        // coreml_options["RequireStaticShapes"] = "1";           // Enforce static shapes (faster, but model must support it)
        coreml_options["ModelFormat"] = "MLProgram";           // "MLModel" (legacy) or "MLProgram" (newer, better perf on macOS 13+)
        // coreml_options["CacheDir"] = "/tmp/onnx_coreml_cache"; // optional: cache converted .mlpackage / .mlmodel files
        sessionOptions.AppendExecutionProvider("CoreML", coreml_options);
    } else if (use_coreml) {
        std::cout<<"CoreML not available in this ONNX Runtime Build -> fallback to CPU\n";
        std::cout<<"Using CPU\n";
    }

    session = Ort::Session(env, modelPath.c_str(), sessionOptions);

    Ort::AllocatorWithDefaultOptions allocator;

    // Retrieve input tensor shape information
    Ort::TypeInfo inputTypeInfo = session.GetInputTypeInfo(0);
    std::vector<int64_t> inputTensorShapeVec = inputTypeInfo.GetTensorTypeAndShapeInfo().GetShape();
    isDynamicInputShape = (inputTensorShapeVec.size() >= 4) && (inputTensorShapeVec[2] == -1 && inputTensorShapeVec[3] == -1); // Check for dynamic dimensions

    // Allocate and store input node names
    auto input_name = session.GetInputNameAllocated(0, allocator);
    inputNodeNameAllocatedStrings.push_back(std::move(input_name));
    inputNames.push_back(inputNodeNameAllocatedStrings.back().get());

    // Allocate and store output node names
    auto output_name = session.GetOutputNameAllocated(0, allocator);
    outputNodeNameAllocatedStrings.push_back(std::move(output_name));
    outputNames.push_back(outputNodeNameAllocatedStrings.back().get());

    // Set the expected input image shape based on the model's input tensor
    if (inputTensorShapeVec.size() >= 4)
    {
        inputImageShape = cv::Size(static_cast<int>(inputTensorShapeVec[3]), static_cast<int>(inputTensorShapeVec[2]));
    }
    else
    {
        throw std::runtime_error("Invalid input tensor shape.");
    }

    // Get the number of input and output nodes
    numInputNodes = session.GetInputCount();
    numOutputNodes = session.GetOutputCount();

    std::cout << "Model loaded successfully with " << numInputNodes << " input nodes and " << numOutputNodes << " output nodes." << std::endl;
}

void PoseEstimator::drawBoundingBox(cv::Mat &image, const std::vector<Detection> &detections) const
{
    utils::drawPoseEstimation(image, detections);
}

// Preprocess function implementation
cv::Mat PoseEstimator::preprocess(const cv::Mat &image, float *&blob, std::vector<int64_t> &inputTensorShape)
{
    // DEBUG_PRINT("Starting preprocessing");

    cv::Mat resizedImage;
    // Resize and pad the image using letterBox utility
    utils::letterBox(image, resizedImage, inputImageShape, cv::Scalar(114, 114, 114), isDynamicInputShape, false, true, 32);

    // Update input tensor shape based on resized image dimensions
    inputTensorShape[2] = resizedImage.rows;
    inputTensorShape[3] = resizedImage.cols;

    // Convert image to float and normalize to [0, 1]
    resizedImage.convertTo(resizedImage, CV_32FC3, 1 / 255.0f);

    // Allocate memory for the image blob in CHW format
    blob = new float[resizedImage.cols * resizedImage.rows * resizedImage.channels()];

    // Split the image into separate channels and store in the blob
    std::vector<cv::Mat> chw(resizedImage.channels());
    for (int i = 0; i < resizedImage.channels(); ++i)
    {
        chw[i] = cv::Mat(resizedImage.rows, resizedImage.cols, CV_32FC1, blob + i * resizedImage.cols * resizedImage.rows);
    }
    cv::split(resizedImage, chw); // Split channels into the blob

    // DEBUG_PRINT("Preprocessing completed")

    return resizedImage;
}

std::vector<Detection> PoseEstimator::postprocess(
    const cv::Size &originalImageSize,
    const cv::Size &resizedImageShape,
    const std::vector<Ort::Value> &outputTensors,
    float confThreshold,
    float iouThreshold)
{
    // ScopedTimer timer("postprocessing");
    std::vector<Detection> detections;

    const float *rawOutput = outputTensors[0].GetTensorData<float>();
    const std::vector<int64_t> outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();

    // Validate output dimensions
    const size_t numFeatures = outputShape[1];
    const size_t numDetections = outputShape[2];
    const int numKeypoints = 17;
    const int featuresPerKeypoint = 3;

    if (numFeatures != 4 + 1 + numKeypoints * featuresPerKeypoint)
    {
        std::cerr << "Invalid output shape for pose estimation model" << std::endl;
        return detections;
    }

    // Calculate letterbox padding parameters
    const float scale = std::min(static_cast<float>(resizedImageShape.width) / originalImageSize.width,
                                 static_cast<float>(resizedImageShape.height) / originalImageSize.height);
    const cv::Size scaledSize(originalImageSize.width * scale, originalImageSize.height * scale);
    const cv::Point2f padding((resizedImageShape.width - scaledSize.width) / 2.0f,
                              (resizedImageShape.height - scaledSize.height) / 2.0f);

    // Process each detection
    std::vector<BoundingBox> boxes;
    std::vector<float> confidences;
    std::vector<std::vector<KeyPoint>> allKeypoints;

    for (size_t d = 0; d < numDetections; ++d)
    {
        const float objConfidence = rawOutput[4 * numDetections + d];
        if (objConfidence < confThreshold)
            continue;

        // Decode bounding box
        const float cx = rawOutput[0 * numDetections + d];
        const float cy = rawOutput[1 * numDetections + d];
        const float w = rawOutput[2 * numDetections + d];
        const float h = rawOutput[3 * numDetections + d];

        // Convert to original image coordinates
        BoundingBox box;
        box.x = static_cast<int>((cx - padding.x - w / 2) / scale);
        box.y = static_cast<int>((cy - padding.y - h / 2) / scale);
        box.width = static_cast<int>(w / scale);
        box.height = static_cast<int>(h / scale);

        // Clip to image boundaries
        box.x = utils::clamp(box.x, 0, originalImageSize.width - box.width);
        box.y = utils::clamp(box.y, 0, originalImageSize.height - box.height);
        box.width = utils::clamp(box.width, 0, originalImageSize.width - box.x);
        box.height = utils::clamp(box.height, 0, originalImageSize.height - box.y);

        // Extract keypoints
        std::vector<KeyPoint> keypoints;
        for (int k = 0; k < numKeypoints; ++k)
        {
            const int offset = 5 + k * featuresPerKeypoint;
            KeyPoint kpt;
            kpt.x = (rawOutput[offset * numDetections + d] - padding.x) / scale;
            kpt.y = (rawOutput[(offset + 1) * numDetections + d] - padding.y) / scale;
            kpt.confidence = 1.0f / (1.0f + std::exp(-rawOutput[(offset + 2) * numDetections + d]));

            // Clip keypoints to image boundaries
            kpt.x = utils::clamp(kpt.x, 0.0f, static_cast<float>(originalImageSize.width - 1));
            kpt.y = utils::clamp(kpt.y, 0.0f, static_cast<float>(originalImageSize.height - 1));

            keypoints.emplace_back(kpt);
        }

        // Store detection components
        boxes.emplace_back(box);
        confidences.emplace_back(objConfidence);
        allKeypoints.emplace_back(keypoints);
    }

    // Apply Non-Maximum Suppression
    std::vector<int> indices;
    utils::NMSBoxes(boxes, confidences, confThreshold, iouThreshold, indices);

    // Create final detections
    for (int idx : indices)
    {
        Detection det;
        // After (convert cv::Rect to BoundingBox)
        det.box.x = boxes[idx].x;
        det.box.y = boxes[idx].y;
        det.box.width = boxes[idx].width;
        det.box.height = boxes[idx].height;
        det.conf = confidences[idx];
        det.classId = 0; // Single class (person)
        det.keypoints = allKeypoints[idx];
        detections.emplace_back(det);
    }

    return detections;
}

std::vector<Detection> PoseEstimator::detect(const cv::Mat &image, float confThreshold, float iouThreshold)
{
    // ScopedTimer timer("Overall detection");

    float *blobPtr = nullptr; // Pointer to hold preprocessed image data
    // Define the shape of the input tensor (batch size, channels, height, width)
    std::vector<int64_t> inputTensorShape = {1, 3, inputImageShape.height, inputImageShape.width};

    // Preprocess the image and obtain a pointer to the blob
    cv::Mat preprocessedImage = preprocess(image, blobPtr, inputTensorShape);

    // Compute the total number of elements in the input tensor
    size_t inputTensorSize = utils::vectorProduct(inputTensorShape);

    // Create a vector from the blob data for ONNX Runtime input
    std::vector<float> inputTensorValues(blobPtr, blobPtr + inputTensorSize);

    delete[] blobPtr; // Free the allocated memory for the blob

    // Create an Ort memory info object (can be cached if used repeatedly)
    static Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // Create input tensor object using the preprocessed data
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memoryInfo,
        inputTensorValues.data(),
        inputTensorSize,
        inputTensorShape.data(),
        inputTensorShape.size());

    // Run the inference session with the input tensor and retrieve output tensors
    std::vector<Ort::Value> outputTensors = session.Run(
        Ort::RunOptions{nullptr},
        inputNames.data(),
        &inputTensor,
        numInputNodes,
        outputNames.data(),
        numOutputNodes);

    // Determine the resized image shape based on input tensor shape
    cv::Size resizedImageShape(static_cast<int>(inputTensorShape[3]), static_cast<int>(inputTensorShape[2]));

    // Postprocess the output tensors to obtain detections
    std::vector<Detection> detections = postprocess(image.size(), resizedImageShape, outputTensors, confThreshold, iouThreshold);

    return detections; // Return the vector of detections
}
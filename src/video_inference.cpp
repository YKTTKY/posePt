#include <iostream>
#include <string>
#include <thread>
#include <atomic>
#include <vector>
#include <iomanip>
#include <regex>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "pose/pose_estimator.h"
#include "safe_queue/safe_queue.h"
#include "data_types.hpp"


std::string getNextOutputFilename(const std::string& base_path, const std::string& extension);

int main(int argc, char* argv[]){

    std::string video_file; // Path to video file
    std::string model_path; // Path to ONNX model
    std::string label_path; // Path to label file (CoCo objet classes)
    bool use_gpu = false;   // Flag to indicate whether to use GPU for inference

    for (int i = 1 ; i < argc; ++i ) {
        std::string arg = argv[i];
        if (arg == "--video" && i + 1 < argc) {
            video_file = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--labels" && i + 1 < argc) {
            label_path = argv[++i];
        } else if (arg == "--use_gpu") {
            use_gpu = true;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            return EXIT_FAILURE;
        }
    }
    // initialize poseEstimator:
    PoseEstimator poseEstimator(model_path, "n/a", use_gpu);


    cv::VideoCapture cap(video_file);
    if (!cap.isOpened()) {
        std::cerr<< "Error : Could not open or find the video file.\n";
        return EXIT_FAILURE; 
    }

    int frameWidth  = static_cast<int>( cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frameHeight = static_cast<int>( cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
    int fourcc      = static_cast<int>( cap.get(cv::CAP_PROP_FOURCC));
    // Try these codecs in order:
    std::vector<std::pair<int, std::string>> codecs_to_try = {
    {cv::VideoWriter::fourcc('m', 'p', '4', 'v'), "mp4v (MPEG-4)"},
    {cv::VideoWriter::fourcc('a', 'v', 'c', '1'), "avc1 (H.264)"},
    {cv::VideoWriter::fourcc('X', 'V', 'I', 'D'), "XVID"},
    {0, "Default codec"}
    };
    cv::VideoWriter out;
    bool success = false;
    for (const auto& [codec, name] : codecs_to_try) {
    std::cout << "Trying codec: " << name << " (" << codec << ")\n";
    out.open("vol/output.mp4", codec, fps, cv::Size(frameWidth, frameHeight), true);
    
    if (out.isOpened()) {
        std::cout << "✅ Successfully opened VideoWriter with " << name << std::endl;
        success = true;
        break;
    } else {
        std::cout << "❌ Failed with " << name << std::endl;
    }
    }
    if (!success) {
    std::cerr << "Error: Could not open video writer with any codec!\n";
    return EXIT_FAILURE;
    }   
    // Thread safe queues and processing
    // Thread Queues
    SafeQueue<cv::Mat> frameQueue;
    SafeQueue<std::pair<int, cv::Mat>> processedQueue;
    // Flag to indicate processing completion
    std::atomic<bool> processingDone(false);

    // Capture thread
    std::thread captureThread([&]() {
        cv::Mat frame;
        int frameCount = 0;
        while (cap.read(frame))
        {
            frameQueue.enqueue(frame.clone()); // Clone to ensure thread safety
            frameCount++;
        }
        frameQueue.setFinished();
    }
    );
    // Processing thread
    std::thread processingThread( [&](){
        cv::Mat frame;
        int frameIndex = 0;
        while(frameQueue.dequeue(frame))
        {
            std::vector<Detection> results = poseEstimator.detect(frame);
            poseEstimator.drawBoundingBox(frame, results);
            processedQueue.enqueue(std::make_pair(frameIndex++, frame));
        }
        processedQueue.setFinished();
    }
    );
    // Writing thread
    std::thread writingThread([&](){
        std::pair<int, cv::Mat> processedFrame;
        while (processedQueue.dequeue(processedFrame))
        {
            out.write(processedFrame.second);
        }
    }
    );

    // Wait for all threads to finish
    captureThread.join();
    processingThread.join();
    writingThread.join();

    // Release resources
    cap.release();
    out.release();
    cv::destroyAllWindows();

    std::cout << "Video processing completed successfully." << std::endl;

    return EXIT_SUCCESS;
} 

std::string getNextOutputFilename(const std::string& base_path, const std::string& extension) {
    namespace fs = std::filesystem;
    
    // Parse the base_path into directory and filename stem
    fs::path base_p(base_path);
    fs::path directory = base_p.parent_path();
    std::string filename_stem = base_p.filename().string();
    
    // If no directory specified, use current directory
    if (directory.empty()) {
        directory = fs::current_path();
    }
    
    // Ensure the directory exists
    fs::create_directories(directory);
    
    // Pattern to match: filename_stem-####.extension
    std::string pattern = filename_stem + "_run\\d{4}\\" + extension;
    std::regex file_regex(pattern);
    
    int max_number = 0;
    
    // Search in the extracted directory
    try {
        for (const auto& entry : fs::directory_iterator(directory)) {
            if (entry.is_regular_file()) {
                std::string filename = entry.path().filename().string();
                if (std::regex_match(filename, file_regex)) {
                    std::string number_str = filename.substr(
                        filename_stem.length() + 1,  // skip "stem-"
                        4                           // take 4 digits
                    );
                    try {
                        int number = std::stoi(number_str);
                        max_number = std::max(max_number, number);
                    } catch (const std::exception&) {
                        // Skip if conversion fails
                    }
                }
            }
        }
    } catch (const fs::filesystem_error& e) {
        std::cerr << "Warning: Could not scan directory " 
                  << directory << ": " << e.what() << std::endl;
    }
    
    // Generate next filename with full path
    std::ostringstream oss;
    oss << filename_stem << "_run" << std::setfill('0') << std::setw(4) 
        << (max_number + 1) << extension;
    
    return (directory / oss.str()).string();
}

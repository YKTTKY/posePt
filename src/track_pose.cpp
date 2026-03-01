#include <iostream>
#include <string>
#include <thread>
#include <atomic>
#include <vector>
#include <iomanip>
#include <regex>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "pose/pose_tracker.hpp"
#include "safe_queue/safe_queue.h"
#include "data_types.hpp"

int main(int argc, char* argv[]) {
    std::string video_file;
    std::string model_path;
    std::string label_path;
    bool use_gpu = false;
    for (int i = 1 ; i < argc; ++i) {
        std::string arg = argv[i];
        if(arg == "--video" && i+1 < argc) {
            video_file = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--label" && i + 1 < argc) {
            label_path = argv[++i];
        } else if (arg == "--use_gpu"){
            use_gpu = true;
        } else {
            std::cerr << "UNKNOWN ARGUMENT:" << arg << std::endl;
            return EXIT_FAILURE;
        }
    }
    // tracker :
    PoseTracker poseTracker(model_path, "");

    cv::VideoCapture cap(video_file);
    if(!cap.isOpened()) {
        std::cerr<< "Error: Could Not Open or Find the video file. file: "<< video_file <<"\n";
        return EXIT_FAILURE;
    }
    int frameWidth = static_cast<int> ( cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frameHeight = static_cast<int> ( cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
    int fourcc      = static_cast<int>( cap.get(cv::CAP_PROP_FOURCC));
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
    out.open("vol/track_output_snatch.mp4", codec, fps, cv::Size(frameWidth, frameHeight), true);
    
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
    // RUN :
    SafeQueue<cv::Mat> frameQueue; 
    SafeQueue<std::pair<int, cv::Mat>> processedQueue;
    std::atomic<bool> processingDone(false);

    std::thread captureThread([&]() {
        cv::Mat frame;
        int frameCount = 0;
        while (cap.read(frame))
        {
            frameQueue.enqueue(frame.clone());
            frameCount++;
        }
        frameQueue.setFinished();
    });
    std::thread processingThread([&]() {
        cv::Mat frame;
        int frameIndex = 0;
        while(frameQueue.dequeue(frame)) {
            // std::vector<Detection> results = poseTracker.track(frame);
            // [debug]
            auto [results, rawResults] = poseTracker.track(frame);
            poseTracker.drawTrackedPoses(frame, results, rawResults);
            processedQueue.enqueue(std::make_pair(frameIndex++, frame));
        } 
        processedQueue.setFinished();
    });
    std::thread writingThread([&]() {
        std::pair<int, cv::Mat> processedFrame;
        while(processedQueue.dequeue(processedFrame)){
            out.write(processedFrame.second);
        }
    });
    captureThread.join();
    processingThread.join();
    writingThread.join();
    cap.release();
    out.release();
    cv::destroyAllWindows();
    std::cout<<"Finish tracking the video input.\n";
    return EXIT_SUCCESS;
}
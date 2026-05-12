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
#include "angle_graph.hpp"
#include "analyzer/geometry.hpp"

int main(int argc, char *argv[])
{
    std::string video_file;
    std::string model_path;
    std::string label_path;
    bool use_gpu = false;
    bool enable_graph = false;
    bool multi_person = false;
    std::string output_path;
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "--video" && i + 1 < argc)
        {
            video_file = argv[++i];
        }
        else if (arg == "--model" && i + 1 < argc)
        {
            model_path = argv[++i];
        }
        else if (arg == "--label" && i + 1 < argc)
        {
            label_path = argv[++i];
        }
        else if (arg == "--use_gpu")
        {
            use_gpu = true;
        }
        else if (arg == "--graph")
        {
            enable_graph = true;
        }
        else if (arg == "--output" && i + 1 < argc)
        {
            output_path = argv[++i];
        }
        else if (arg == "--multi-person")
        {
            multi_person = true;
        }
        else
        {
            std::cerr << "UNKNOWN ARGUMENT:" << arg << std::endl;
            return EXIT_FAILURE;
        }
    }
    // tracker :
    PoseTracker poseTracker(model_path, "", 17, use_gpu);
    if (multi_person) {
        poseTracker.setTrackSinglePerson(false);
        std::cout << "Multi-person tracking enabled.\n";
    } else {
        std::cout << "Single-person tracking enabled (default).\n";
    }

    cv::VideoCapture cap(video_file);
    if (!cap.isOpened())
    {
        std::cerr << "Error: Could Not Open or Find the video file. file: " << video_file << "\n";
        return EXIT_FAILURE;
    }
    int frameWidth = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frameHeight = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));

    // CONDITIONAL GRAPH SETUP:
    std::unique_ptr<AngleGraph> angleGraphPtr;
    int outputWidth = frameWidth;

    if (enable_graph)
    {
        float graphRatio = 2.00f; // Graph takes 40% of video width
        angleGraphPtr = std::make_unique<AngleGraph>(frameWidth, frameHeight, graphRatio, 300);
        outputWidth = frameWidth + angleGraphPtr->getWidth();
        std::cout << "✓ AngleGraph enabled. Output resolution: "
                  << outputWidth << "x" << frameHeight << "\n";
    }
    // OUTPUT FILE LOGIC
    namespace fs = std::filesystem;
    std::string final_output_path = output_path;
    if (final_output_path.empty()) {
        // Derive from video_file: use stem + _graph_<YYYYMMDD_HHMMSS>.mp4, put in vol/ if input is relative
        std::string base_dir = "vol";
        try {
            fs::path input_path(video_file);
            base_dir = input_path.has_parent_path() ? input_path.parent_path().string() : "vol";
            auto now = std::chrono::system_clock::now();
            std::time_t now_c = std::chrono::system_clock::to_time_t(now);
            std::tm* parts = std::localtime(&now_c);
            char timebuf[20];
            std::strftime(timebuf, sizeof(timebuf), "%Y%m%d_%H%M%S", parts);
            std::string stem = input_path.stem().string();
            final_output_path = base_dir + "/" + stem + "_graph_" + timebuf + ".mp4";
        } catch (...) { 
            final_output_path = "vol/track_output_graph_autogen.mp4"; 
        }
    } else {
        fs::path out_path(final_output_path);
        if (fs::exists(final_output_path)) {
            // Append a timestamp if the file exists to avoid overwrite
            auto now = std::chrono::system_clock::now();
            std::time_t now_c = std::chrono::system_clock::to_time_t(now);
            std::tm* parts = std::localtime(&now_c);
            char timebuf[20];
            std::strftime(timebuf, sizeof(timebuf), "%H%M%S", parts);
            final_output_path = out_path.parent_path().string() + "/" + out_path.stem().string() + "_" + timebuf + out_path.extension().string();
            std::cerr << "Warning: Output file exists, writing to: " << final_output_path << "\n";
        }
    }
    // Ensure directory exists
    try {
        fs::path dir = fs::path(final_output_path).parent_path();
        if (!dir.empty() && !fs::exists(dir)) {
            fs::create_directories(dir);
        }
    } catch (const std::exception& e) {
        std::cerr << "Could not create output directory: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "Output video will be saved as: " << final_output_path << "\n";
    // Video WRITER WITH DYNAMIC SIZE
    std::vector<std::pair<int, std::string>> codecs_to_try = {
        {cv::VideoWriter::fourcc('m', 'p', '4', 'v'), "mp4v (MPEG-4)"},
        {cv::VideoWriter::fourcc('a', 'v', 'c', '1'), "avc1 (H.264)"},
        {cv::VideoWriter::fourcc('X', 'V', 'I', 'D'), "XVID"},
        {0, "Default codec"}};

    cv::VideoWriter out;
    bool success = false;
    for (const auto &[codec, name] : codecs_to_try)
    {
        std::cout << "Trying codec: " << name << " (" << codec << ")\n";
        out.open(final_output_path, codec, fps, cv::Size(outputWidth, frameHeight), true);

        if (out.isOpened())
        {
            std::cout << "✅ Successfully opened VideoWriter with " << name << std::endl;
            success = true;
            break;
        }
        else
        {
            std::cout << "❌ Failed with " << name << std::endl;
        }
    }
    if (!success)
    {
        std::cerr << "Error: Could not open video writer with any codec!\n";
        return EXIT_FAILURE;
    }

    // RUN :
    SafeQueue<cv::Mat> frameQueue;
    SafeQueue<std::pair<int, cv::Mat>> processedQueue;
    std::atomic<bool> processingDone(false);

    // ← Pass angleGraphPtr to threads (nullptr if disabled)
    AngleGraph *graphPtr = enable_graph ? angleGraphPtr.get() : nullptr;

    std::thread captureThread([&]()
                              {
        cv::Mat frame;
        int frameCount = 0;
        while (cap.read(frame))
        {
            frameQueue.enqueue(frame.clone());
            frameCount++;
        }
        frameQueue.setFinished(); });
    std::thread processingThread([&]()
                                 {
        cv::Mat frame;
        int frameIndex = 0;
        while(frameQueue.dequeue(frame)) {
            // std::vector<Detection> results = poseTracker.track(frame);
            // [debug]
            auto [results, rawResults] = poseTracker.track(frame);
            poseTracker.drawTrackedPoses(frame, results, rawResults);

            if(graphPtr) {
               // Calculate multiple angles
               std::map<std::string, float> frame_angles;

               if (!results.empty() && results[0].keypoints.size() >= 17) {
                    const auto& kp = results[0].keypoints;

                    // Confidence threshold
                    const float conf_thresh = 0.5f;

                    // Right leg angles (COCO format)
                    if (kp[12].confidence > conf_thresh && kp[14].confidence > conf_thresh && kp[16].confidence > conf_thresh) {
                        frame_angles["Knee_R"] = calculateAngle(
                            {kp[12].x, kp[12].y}, {kp[14].x, kp[14].y}, {kp[16].x, kp[16].y});
                        }
                    
                    if (kp[6].confidence > conf_thresh && kp[12].confidence > conf_thresh && kp[14].confidence > conf_thresh) {
                        frame_angles["Hip_R"] = calculateAngle(
                            {kp[6].x, kp[6].y}, {kp[12].x, kp[12].y}, {kp[14].x, kp[14].y});
                        }
                    
                    // Trunk lean (using average of shoulders and hips)
                    if (kp[11].confidence > conf_thresh && kp[12].confidence > conf_thresh &&
                        kp[5].confidence > conf_thresh && kp[6].confidence > conf_thresh) {
                        
                        cv::Point2f hip_avg((kp[11].x + kp[12].x)/2, (kp[11].y + kp[12].y)/2);
                        cv::Point2f shoulder_avg((kp[5].x + kp[6].x)/2, (kp[5].y + kp[6].y)/2);
                        frame_angles["TrunkLean"] = calculateTrunkLean({hip_avg.x, hip_avg.y}, {shoulder_avg.x, shoulder_avg.y});
                        }
                    
                    // Left leg angles (optional)
                    if (kp[11].confidence > conf_thresh && kp[13].confidence > conf_thresh && kp[15].confidence > conf_thresh) {
                        frame_angles["Knee_L"] = calculateAngle(
                            {kp[11].x, kp[11].y}, {kp[13].x, kp[13].y}, {kp[15].x, kp[15].y});
                        }
                    if (kp[5].confidence > conf_thresh && kp[11].confidence > conf_thresh && kp[13].confidence > conf_thresh) {
                        frame_angles["Hip_L"] = calculateAngle(
                            {kp[5].x, kp[5].y}, {kp[11].x, kp[11].y}, {kp[13].x, kp[13].y});
                        }
                }
                 // Add all calculated angles to graph
                for (const auto& [name, value] : frame_angles) {
                        graphPtr->addData(name, value);
                    }

                // For angles not detected this frame, add -1 to maintain history alignment
                // (Optional: skip if you prefer gaps)
                
                // Draw graph and concatenate
                cv::Mat graphMat = graphPtr->draw();
                if (graphMat.rows != frame.rows) {
                    cv::resize(graphMat, graphMat, cv::Size(graphMat.cols, frame.rows));
                }

                cv::Mat combined;
                cv::hconcat(frame, graphMat, combined);
                processedQueue.enqueue(std::make_pair(frameIndex++, combined));

            } else {
                // Normal path without graph
                processedQueue.enqueue(std::make_pair(frameIndex++, frame));
            }
        } 
        processedQueue.setFinished(); });
    std::thread writingThread([&]()
                              {
        std::pair<int, cv::Mat> processedFrame;
        while(processedQueue.dequeue(processedFrame)){
            out.write(processedFrame.second);
        } });
    captureThread.join();
    processingThread.join();
    writingThread.join();
    cap.release();
    out.release();
    cv::destroyAllWindows();
    std::cout << "Finish tracking the video input.\n";
    return EXIT_SUCCESS;
}
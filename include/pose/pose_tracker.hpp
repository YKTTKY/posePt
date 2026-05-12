// pose_tracker.hpp - Updated for keypoint smoothing
#ifndef POSE_TRACKER_H
#define POSE_TRACKER_H

#include "pose_estimator.h"
#include "kalman/kalman_filter.h"
#include <unordered_map>
#include <vector>

struct TrackedSkeleton {
    Detection detection;  // Contains the skeleton keypoints
    std::vector<KalmanFilter> keypointFilters; // One filter per keypoint
    int trackedFrames;
    bool isActive;
    int trackId;
};

class PoseTracker {
public:
    PoseTracker(const std::string &modelPath, 
                const std::string &labelPath, 
                int numKeypoints = 17, // COCO format has 17 keypoints
                bool useGPU = false);
    
    std::pair<std::vector<Detection>, std::vector<Detection>> track(const cv::Mat &image, 
                                float confThreshold = 0.4f, 
                                float iouThreshold = 0.5f,
                                float maxDisplacement = 50.0f);
    
    void drawTrackedPoses(cv::Mat &image, const std::vector<Detection> &detections, const std::vector<Detection> &rawDetections) const;

    void setTrackSinglePerson(bool enable) { track_single_person = enable; }
    bool getTrackSinglePerson() const { return track_single_person; }

    void reset();

private:
    PoseEstimator poseEstimator;
    std::unordered_map<int, TrackedSkeleton> trackedSkeletons;
    int nextTrackId;
    int numKeypoints;
    bool track_single_person = true;
    
    std::vector<std::pair<int, int>> associateDetections(
        const std::vector<Detection> &newDetections,
        const std::vector<int> &activeTrackIds);
    
    void updateTracks(const std::vector<Detection> &newDetections,
                     const std::vector<std::pair<int, int>> &associations);
    
    // Create Kalman filters for all keypoints of a skeleton
    std::vector<KalmanFilter> createKeypointFilters(const Detection &detection);
    
    // Update skeleton using Kalman filtered keypoints
    Detection applyKalmanToSkeleton(const Detection &rawDetection, 
                                   std::vector<KalmanFilter> &filters);
};

#endif
// pose_tracker.cpp - Updated for keypoint smoothing
#include "pose_tracker.hpp"
#include <algorithm>
#include <limits>
#include <unordered_set>
#include <utility> 
#include <cmath>

PoseTracker::PoseTracker(const std::string &modelPath, 
                        const std::string &labelPath, 
                        int numKeypoints_,
                        bool useGPU) 
    : poseEstimator(modelPath, labelPath, useGPU), 
      nextTrackId(0), 
      numKeypoints(numKeypoints_) {}

std::vector<KalmanFilter> PoseTracker::createKeypointFilters(const Detection &detection) {
    std::vector<KalmanFilter> filters;
    filters.reserve(detection.keypoints.size());
    
    for (const auto& kp : detection.keypoints) {
        KalmanFilter filter;
        KeyPoint initialPos(kp.x, kp.y, kp.confidence);
        filter.initialize(initialPos);
        filters.push_back(filter);
    }
    
    return filters;
}

Detection PoseTracker::applyKalmanToSkeleton(const Detection &rawDetection, 
                                            std::vector<KalmanFilter> &filters) {
    Detection filteredDetection = rawDetection;
    filteredDetection.keypoints.clear();
    filteredDetection.keypoints.reserve(filters.size());
    
    for (size_t i = 0; i < filters.size() && i < rawDetection.keypoints.size(); ++i) {
        const auto& rawKeypoint = rawDetection.keypoints[i];
        
        // Use raw keypoint as measurement for Kalman filter
        KeyPoint measurement(rawKeypoint.x, rawKeypoint.y, rawKeypoint.confidence);
        KeyPoint filteredKeypoint = filters[i].update(measurement);
        
        // Update the keypoint with filtered position
        filteredDetection.keypoints.push_back({
            filteredKeypoint.x, 
            filteredKeypoint.y, 
            filteredKeypoint.confidence
        });
    }
    
    return filteredDetection;
}

std::pair<std::vector<Detection>, std::vector<Detection>> PoseTracker::track(const cv::Mat &image, 
                                         float confThreshold, 
                                         float iouThreshold,
                                         float maxDisplacement) {
    std::vector<Detection> rawDetections = poseEstimator.detect(
        image, confThreshold, iouThreshold);
    
    // Get active track IDs
    std::vector<int> activeTrackIds;
    for (const auto& [id, trackedSkeleton] : trackedSkeletons) {
        if (trackedSkeleton.isActive) {
            activeTrackIds.push_back(id);
        }
    }
    
    auto associations = associateDetections(rawDetections, activeTrackIds);
    updateTracks(rawDetections, associations);
    
    // Return tracked skeletons with smoothed keypoints
    std::vector<Detection> trackedDetections;
    for (const auto& [id, trackedSkeleton] : trackedSkeletons) {
        if (trackedSkeleton.isActive) {
            trackedDetections.push_back(trackedSkeleton.detection);
        }
    }

    // Filter to single main person if enabled
    if (track_single_person && !trackedDetections.empty()) {
        Detection* best = &trackedDetections[0];
        float best_area = best->box.width * best->box.height;
        float best_conf = best->conf;

        for (size_t i = 1; i < trackedDetections.size(); ++i) {
            float area = trackedDetections[i].box.width * trackedDetections[i].box.height;
            if (area > best_area) {
                best = &trackedDetections[i];
                best_area = area;
                best_conf = trackedDetections[i].conf;
            } else if (std::abs(area - best_area) < 0.5f && trackedDetections[i].conf > best_conf) {
                best = &trackedDetections[i];
                best_area = area;
                best_conf = trackedDetections[i].conf;
            }
        }
        std::vector<Detection> single = {*best};
        return std::make_pair(single, rawDetections);
    }

    return std::make_pair(trackedDetections, rawDetections);
    // return trackedDetections;
}

std::vector<std::pair<int, int>> PoseTracker::associateDetections(
    const std::vector<Detection> &newDetections,
    const std::vector<int> &activeTrackIds) {
    
    std::vector<std::pair<int, int>> associations; // {detection_idx, track_id}
    
    for (size_t detIdx = 0; detIdx < newDetections.size(); ++detIdx) {
        float minDistance = std::numeric_limits<float>::max();
        int bestTrackId = -1;
        
        for (int trackId : activeTrackIds) {
            auto& trackedSkeleton = trackedSkeletons[trackId];
            
            // Predict current position using Kalman filter
            // Calculate centroid of tracked skeleton
            float predictedX = 0, predictedY = 0;
            int validKeypoints = 0;
            
            for (auto& filter : trackedSkeleton.keypointFilters) {
                KeyPoint predictedPos = filter.predict();
                predictedX += predictedPos.x;
                predictedY += predictedPos.y;
                validKeypoints++;
            }
            
            if (validKeypoints > 0) {
                predictedX /= validKeypoints;
                predictedY /= validKeypoints;
            } else {
                continue; // Skip if no valid keypoints
            }
            
            // Calculate centroid of new detection
            float newX = 0, newY = 0;
            for (const auto& kp : newDetections[detIdx].keypoints) {
                newX += kp.x;
                newY += kp.y;
            }
            if (!newDetections[detIdx].keypoints.empty()) {
                newX /= newDetections[detIdx].keypoints.size();
                newY /= newDetections[detIdx].keypoints.size();
            }
            
            // Calculate distance between centroids
            float distance = std::sqrt(std::pow(newX - predictedX, 2) + 
                                     std::pow(newY - predictedY, 2));
            
            if (distance < minDistance && distance < 50.0f) { // Threshold for association
                minDistance = distance;
                bestTrackId = trackId;
            }
        }
        
        if (bestTrackId != -1) {
            associations.push_back({static_cast<int>(detIdx), bestTrackId});
        }
    }
    
    // Create the set here, outside the loop
    std::unordered_set<int> associatedDetections;
    for (const auto& [detIdx, trackId] : associations) {
        associatedDetections.insert(detIdx);
    }
    
    return associations;
}

void PoseTracker::updateTracks(const std::vector<Detection> &newDetections,
                              const std::vector<std::pair<int, int>> &associations) {
    
    // Mark all tracks as inactive
    for (auto& [id, trackedSkeleton] : trackedSkeletons) {
        trackedSkeleton.isActive = false;
    }
    
    // Update associated tracks
    for (const auto& [detIdx, trackId] : associations) {
        auto& trackedSkeleton = trackedSkeletons[trackId];
        
        // Apply Kalman filtering to each keypoint
        Detection filteredDetection = applyKalmanToSkeleton(
            newDetections[detIdx], 
            trackedSkeleton.keypointFilters
        );
        
        trackedSkeleton.detection = filteredDetection;
        trackedSkeleton.trackedFrames++;
        trackedSkeleton.isActive = true;
    }
    
    // Create new tracks for unassociated detections
    std::unordered_set<int> associatedDetections;
    for (const auto& [detIdx, trackId] : associations) {
        associatedDetections.insert(detIdx);
    }
    
    for (size_t detIdx = 0; detIdx < newDetections.size(); ++detIdx) {
        if (associatedDetections.find(detIdx) == associatedDetections.end()) {
            // Create new track with Kalman filters for all keypoints
            TrackedSkeleton newTrack;
            newTrack.detection = newDetections[detIdx];
            newTrack.keypointFilters = createKeypointFilters(newDetections[detIdx]);
            newTrack.trackedFrames = 1;
            newTrack.isActive = true;
            newTrack.trackId = nextTrackId++;
            
            trackedSkeletons[newTrack.trackId] = newTrack;
        }
    }
    
    // Clean up inactive tracks (optional)
    auto it = trackedSkeletons.begin();
    while (it != trackedSkeletons.end()) {
        if (!it->second.isActive && it->second.trackedFrames > 5) {
            it = trackedSkeletons.erase(it);
        } else {
            ++it;
        }
    }
}

void PoseTracker::drawTrackedPoses(cv::Mat &image, const std::vector<Detection> &detections, const std::vector<Detection> &rawDetections) const {
    if (track_single_person && !detections.empty()) {
        const auto& detection = detections[0];
        for (const auto& kp : detection.keypoints) {
            if (kp.confidence > 0.3f) {
                cv::circle(image, cv::Point(kp.x, kp.y), 4, cv::Scalar(0, 255, 0), -1);
            }
        }
        static const std::vector<std::pair<int, int>> skeleton_connections = {
            {0, 1}, {0, 2}, {1, 3}, {2, 4},
            {5, 6}, {5, 7}, {7, 9}, {6, 8}, {8, 10},
            {11, 12}, {5, 11}, {6, 12},
            {11, 13}, {13, 15}, {12, 14}, {14, 16}
        };
        for (const auto& conn : skeleton_connections) {
            if (conn.first < detection.keypoints.size() &&
                conn.second < detection.keypoints.size()) {
                const auto& kp1 = detection.keypoints[conn.first];
                const auto& kp2 = detection.keypoints[conn.second];
                if (kp1.confidence > 0.3f && kp2.confidence > 0.3f) {
                    cv::line(image, cv::Point(kp1.x, kp1.y),
                             cv::Point(kp2.x, kp2.y),
                             cv::Scalar(0, 255, 0), 2);
                }
            }
        }
        return;
    }
    for (const auto& detection : detections) {
        // Draw keypoints
        for (const auto& kp : detection.keypoints) {
            if (kp.confidence > 0.3f) { // Confidence threshold
                cv::circle(image, cv::Point(kp.x, kp.y), 4, cv::Scalar(0, 255, 0), -1);
            }
        }
        // Draw skeleton connections (example for COCO format)
        // You can customize this based on your keypoint format
        static const std::vector<std::pair<int, int>> skeleton_connections = {
            {0, 1}, {0, 2}, {1, 3}, {2, 4}, // head
            {5, 6}, {5, 7}, {7, 9}, {6, 8}, {8, 10}, // arms
            {11, 12}, {5, 11}, {6, 12}, // torso
            {11, 13}, {13, 15}, {12, 14}, {14, 16} // legs
        };
        
        for (const auto& conn : skeleton_connections) {
            if (conn.first < detection.keypoints.size() && 
                conn.second < detection.keypoints.size()) {
                const auto& kp1 = detection.keypoints[conn.first];
                const auto& kp2 = detection.keypoints[conn.second];
                
                if (kp1.confidence > 0.3f && kp2.confidence > 0.3f) {
                    cv::line(image, 
                            cv::Point(kp1.x, kp1.y), 
                            cv::Point(kp2.x, kp2.y), 
                            cv::Scalar(0, 255, 0), 2);
                }
            }
        }
    }
}

void PoseTracker::reset() {
    trackedSkeletons.clear();
    nextTrackId = 0;
}
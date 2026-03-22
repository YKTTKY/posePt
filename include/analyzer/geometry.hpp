#pragma once

#include <opencv2/opencv.hpp>
#include <cmath>
#include <deque>
#include <string>
#include "../data_types.hpp"

// Calculate angle between three points (A, B, C) where B is the pivot.
inline float calculateAngle(const KeyPoint& A, const KeyPoint& B, const KeyPoint& C) {
    float angle = atan2(C.y - B.y, C.x - B.x) - atan2(A.y - B.y, A.x - B.x);
    angle = std::abs(angle * 180.0 / CV_PI);
    // Always return the smaller angle (≤180°)
    if (angle > 180) angle = 360 - angle;
    return angle;
}

// Trunk Lean: angle between vertical and vector from hip to shoulder.
inline float _calculateTrunkLean(const KeyPoint& hip, const KeyPoint& shoulder) {
    cv::Point2f H(hip.x, hip.y); 
    cv::Point2f S(shoulder.x, shoulder.y);
    // vertical vector point up;
    cv::Point2f V(0, -1);
    // vector from hip to shoulser: 
    cv::Point2f trunkV = S - H;

    //Normalize:
    float trunk_len = cv::norm(trunkV);
    if( trunk_len < 1e-5) return 0.0f;
    trunkV /= trunk_len;

    float dot = V.x * trunkV.x + V.y * trunkV.y;
    float angle = acos(dot) * 180.0f / CV_PI;

    // determin direction: positive = leaning forward:
    if (trunkV.x < 0) angle = -angle;
    return angle;
}

inline float calculateTrunkLean(const cv::Point2f& hip, const cv::Point2f& shoulder) {
    float dx = shoulder.x - hip.x;
    float dy = hip.y - shoulder.y;
    float radians = std::atan2(dx, dy);
    float degrees = radians * (180.f / CV_PI);
    return std::abs(degrees);
}
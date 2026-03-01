#ifndef KALMAN_FILTER_H
#define KALMAN_FILTER_H

#include <vector>
#include <opencv2/opencv.hpp>

#include <data_types.hpp>

class KalmanFilter{
private:
    cv::KalmanFilter kf;
    cv::Mat state;       //[x, y, vx, vy] position and velocity.
    cv::Mat measurement; //[x, y]
    bool isInitialized;
public:
    KalmanFilter();
    void setProcessNoiseCov(float val);
    void setMeasurementNoiseCov(float val);
    void initialize(const KeyPoint& kp);
    KeyPoint predict();
    KeyPoint update(const KeyPoint& measurement_kp);
    void reset();
    cv::Point2f getVelocity();
};

#endif
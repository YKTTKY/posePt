#include "kalman/kalman_filter.h"
#include <data_types.hpp>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iomanip>

KalmanFilter::KalmanFilter() : isInitialized(false)
{
    // 4 state variables (x, y, vx, vy), 2 measurement variables (x, y)
    kf = cv::KalmanFilter(4, 2, 0);

    // State transition matrix (constant velocity model)
    kf.transitionMatrix = (cv::Mat_<float>(4, 4) << 1, 0, 1, 0, // x(k+1) = x(k) + vx(k)
                           0, 1, 0, 1,                          // y(k+1) = y(k) + vy(k)
                           0, 0, 1, 0,                          // vx(k+1) = vx(k)
                           0, 0, 0, 1);                         // vy(k+1) = vy(k)

    // Measurement matrix (we only observe position, not velocity)
    kf.measurementMatrix = (cv::Mat_<float>(2, 4) << 1, 0, 0, 0, // z_x = x
                            0, 1, 0, 0);                         // z_y = y

    // Process noise covariance (tuned for pose estimation)
    setProcessNoiseCov(5e-3);

    // Measurement noise covariance (influenced by confidence)
    setMeasurementNoiseCov(2e-2);

    // Error covariance matrix
    cv::setIdentity(kf.errorCovPost, cv::Scalar::all(0.1));

    measurement = cv::Mat::zeros(2, 1, CV_32F);
}

void KalmanFilter::setProcessNoiseCov(float val)
{
    kf.processNoiseCov = cv::Mat::eye(4, 4, CV_32F) * val;
}

void KalmanFilter::setMeasurementNoiseCov(float val)
{
    kf.measurementNoiseCov = cv::Mat::eye(2, 2, CV_32F) * val;
}

void KalmanFilter::initialize(const KeyPoint &kp)
{
    kf.statePre.at<float>(0) = kp.x; // x position
    kf.statePre.at<float>(1) = kp.y; // y position
    kf.statePre.at<float>(2) = 0;    // x velocity
    kf.statePre.at<float>(3) = 0;    // y velocity

    kf.statePost.at<float>(0) = kp.x;
    kf.statePost.at<float>(1) = kp.y;
    kf.statePost.at<float>(2) = 0;
    kf.statePost.at<float>(3) = 0;

    isInitialized = true;
}

KeyPoint KalmanFilter::predict()
{
    if (!isInitialized)
        return KeyPoint();

    cv::Mat prediction = kf.predict();
    return KeyPoint(prediction.at<float>(0), prediction.at<float>(1), 0.5f);
}

KeyPoint KalmanFilter::update(const KeyPoint &measurement_kp)
{
    if (!isInitialized)
    {
        initialize(measurement_kp);
        return measurement_kp;
    }
    // adjust measurement noise based on confidence:
    //  float confidence_factor = 1.0f - measurement_kp.confidence;
    //  confidence_factor = std::max(0.1f, std::min(1.0f, confidence_factor));
    //  kf.measurementNoiseCov = cv::Mat::eye(2, 2, CV_32F) * (1e-3 / (0.1f + measurement_kp.confidence));

    // Prepare measurement matrix
    measurement.at<float>(0) = measurement_kp.x;
    measurement.at<float>(1) = measurement_kp.y;

    // Update the Kalman filter
    cv::Mat estimated = kf.correct(measurement);
    // [debug]
    static int frame_count = 0;
    if (frame_count < 20)
    { // Log first 20 updates
        float raw_x = measurement_kp.x, raw_y = measurement_kp.y;
        float filt_x = estimated.at<float>(0), filt_y = estimated.at<float>(1);
        float diff = cv::norm(cv::Point2f(raw_x, raw_y) - cv::Point2f(filt_x, filt_y));
        /*
                What to look for:
                Diff: 0 px → Filter output equals input → Bug #1 is active (R override)
                Diff: < 0.1 px with motion → Extreme smoothing → Bug #3 (Q too small)
                Diff: 1-3 px with motion → ✅ Healthy smoothing
         */
        std::cout << "[KF] Frame " << std::setw(4) << std::right << frame_count
                  << " | Raw: (" << std::setw(9) << std::fixed << std::setprecision(4) << raw_x
                  << "," << std::setw(9) << std::fixed << std::setprecision(4) << raw_y << ")"
                  << " | Filtered: (" << std::setw(9) << std::fixed << std::setprecision(4) << filt_x
                  << "," << std::setw(9) << std::fixed << std::setprecision(4) << filt_y << ")"
                  << " | Diff: " << std::setw(8) << std::fixed << std::setprecision(4) << diff << " px"
                  << " | Q: " << std::setw(8) << std::fixed << std::setprecision(4) << kf.processNoiseCov.at<float>(0, 0)
                  << " | R: " << std::setw(8) << std::fixed << std::setprecision(4) << kf.measurementNoiseCov.at<float>(0, 0)
                  << "\n";
    }
    frame_count++;

    // Return filtered position with updated confidence
    float filtered_confidence = std::min(0.9f, measurement_kp.confidence + 0.1f);
    return KeyPoint(estimated.at<float>(0), estimated.at<float>(1), filtered_confidence);
}

void KalmanFilter::reset()
{
    isInitialized = false;
    kf.statePost = cv::Mat::zeros(4, 1, CV_32F);
    cv::setIdentity(kf.errorCovPost, cv::Scalar::all(0.1));
}

cv::Point2f KalmanFilter::getVelocity()
{
    if (!isInitialized)
        return cv::Point2f(0, 0);
    return cv::Point2f(kf.statePost.at<float>(2), kf.statePost.at<float>(3));
}
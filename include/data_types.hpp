#ifndef DATA_TYPES_HPP
#define DATA_TYPES_HPP

#include <vector>

struct KeyPoint {
    float x;
    float y;
    float confidence;
    KeyPoint(float x_ = 0, float y_ = 0, float conf_ = 0) 
        : x(x_), y(y_), confidence(conf_) {}
        
    KeyPoint operator+(const KeyPoint& other) const {
        return KeyPoint(x + other.x, y + other.y, 0.7f);
    }
    KeyPoint operator-(const KeyPoint& other) const {
        return KeyPoint(x - other.x, y - other.y, 0.7f);
    }
};

struct BoundingBox {
    int x;
    int y;
    int width;
    int height;
    BoundingBox() : x(0), y(0), width(0), height(0) {}
    BoundingBox(int x_, int y_, int width_, int height_)
        : x(x_), y(y_), width(width_), height(height_) {}
};

struct Detection {
    BoundingBox box;
    float conf{};
    int classId{};
    std::vector<KeyPoint> keypoints;
};

const std::vector<std::pair<int, int>> POSE_SKELETON = {
    // Face connections
    {0,1}, {0,2}, {1,3}, {2,4},
    // Head-to-shoulder connections
    {3,5}, {4,6},
    // Arms
    {5,7}, {7,9}, {6,8}, {8,10},
    // Body
    {5,6}, {5,11}, {6,12}, {11,12},
    // Legs
    {11,13}, {13,15}, {12,14}, {14,16}
};

#endif // DATA_TYPES_HPP
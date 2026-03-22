// angle_graph.hpp
#pragma once

#include <opencv2/opencv.hpp>
#include <deque>
#include <map>
#include <string>
#include <unordered_map>
#include <random>
#include <vector>

class AngleGraph {
public:
    // Constructor: video dimensions + graph ratio + max history
    AngleGraph(int video_width, int video_height, 
               float graph_width_ratio = 0.25f, 
               int max_history = 300);

    // Add angle data by name (creates entry if not exists)
    void addData(const std::string& angle_name, float angle_value);

    // Draw the complete graph with all angles + legend
    cv::Mat draw();
    
    // Get dimensions for hconcat - kept inline for convenience
    int getWidth() const { return graph_width; }
    int getHeight() const { return graph_height; }
    
    // Optional: Clear all history (e.g., on video restart)
    void clear();

private:
    // Data storage
    std::map<std::string, std::deque<float>> angle_histories;
    std::unordered_map<std::string, cv::Scalar> angle_colors;
    
    // Dimensions
    int max_history;
    int graph_width, graph_height;
    int margin_left, margin_right, margin_top, margin_bottom;
    int plot_width, plot_height, legend_height;
    float base_font_scale;
    int base_line_thickness;
    
    // Color generation
    std::unordered_map<std::string, int> color_seed_map;
    std::mt19937 rng;
    
    // Predefined pleasant colors for common angles (fallback)
    const std::vector<cv::Scalar> preset_colors;

    // Helper: calculate layout dimensions (called by constructor)
    void calculateLayout(int video_width, int video_height, float graph_width_ratio);
    
    // Initialization
    void initColorGenerator();
    cv::Scalar generateUniqueColor(const std::string& name);
    
    // Drawing helpers
    void drawAxes(cv::Mat& graph);
    void drawGrid(cv::Mat& graph);
    void drawAngleLines(cv::Mat& graph);
    void drawLegend(cv::Mat& graph);
    void drawTitle(cv::Mat& graph);
};
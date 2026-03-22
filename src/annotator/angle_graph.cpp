// angle_graph.cpp
#include "angle_graph.hpp"
#include <algorithm>
#include <cmath>

// ============================================================================
// Constructor
// ============================================================================
AngleGraph::AngleGraph(int video_width, int video_height, 
                       float graph_width_ratio, int max_history)
    : max_history(max_history),
      preset_colors{
          cv::Scalar(0, 100, 255),    // Red-Blue
          cv::Scalar(0, 200, 100),    // Green
          cv::Scalar(200, 100, 0),    // Orange
          cv::Scalar(150, 0, 200),    // Purple
          cv::Scalar(0, 200, 200),    // Cyan
          cv::Scalar(100, 100, 255),  // Light Blue
          cv::Scalar(200, 150, 0),    // Gold
          cv::Scalar(255, 100, 100)   // Pink
      }
{
    calculateLayout(video_width, video_height, graph_width_ratio);
    initColorGenerator();
}

// ============================================================================
// Public Methods
// ============================================================================
void AngleGraph::addData(const std::string& angle_name, float angle_value) {
    // Initialize deque if new angle name
    if (angle_histories.find(angle_name) == angle_histories.end()) {
        angle_histories[angle_name] = std::deque<float>(max_history, -1.0f);
        // Assign unique color if not already assigned
        if (angle_colors.find(angle_name) == angle_colors.end()) {
            angle_colors[angle_name] = generateUniqueColor(angle_name);
        }
    }
    
    // Add new value, maintain fixed history size
    auto& history = angle_histories[angle_name];
    history.push_back(angle_value);
    if (history.size() > static_cast<size_t>(max_history)) {
        history.pop_front();
    }
}

cv::Mat AngleGraph::draw() {
    cv::Mat graph = cv::Mat::ones(graph_height, graph_width, CV_8UC3) * 255;
    
    // Draw border
    cv::rectangle(graph, cv::Point(0, 0), 
                 cv::Point(graph_width - 1, graph_height - 1), 
                 cv::Scalar(80, 80, 80), base_line_thickness);
    
    // Draw plot area background
    cv::rectangle(graph, 
                 cv::Point(margin_left, margin_top),
                 cv::Point(graph_width - margin_right, graph_height - margin_bottom - legend_height),
                 cv::Scalar(245, 245, 245), cv::FILLED);
    
    // Draw axes
    drawAxes(graph);
    
    // Draw grid lines
    drawGrid(graph);
    
    // Draw each angle's polyline
    drawAngleLines(graph);
    
    // Draw legend
    drawLegend(graph);
    
    // Draw title
    drawTitle(graph);
    
    return graph;
}

void AngleGraph::clear() {
    for (auto& [name, history] : angle_histories) {
        history = std::deque<float>(max_history, -1.0f);
    }
}

// ============================================================================
// Private Helper Methods
// ============================================================================
void AngleGraph::calculateLayout(int video_width, int video_height, float graph_width_ratio) {
    // Calculate proportional dimensions
    graph_width = std::max(300, static_cast<int>(video_width * std::max(graph_width_ratio, 0.35f)));
    graph_height = video_height;

    // Dynamically scale font size based on both width and height for tidy, readable layout
    float font_by_height = static_cast<float>(graph_height) / 600.0f;
    float font_by_width = static_cast<float>(graph_width) / 900.0f;
    base_font_scale = std::clamp((font_by_height + font_by_width) / 2.0f, 0.5f, 1.1f);
    base_line_thickness = std::max(2, static_cast<int>(std::min(graph_height, graph_width) / 300.0f));

    // Proportional margins (more space for labels)
    margin_left = static_cast<int>(graph_width * 0.15f);
    margin_right = static_cast<int>(graph_width * 0.10f);
    margin_top = static_cast<int>(graph_height * 0.10f);
    margin_bottom = static_cast<int>(graph_height * 0.10f);
    legend_height = static_cast<int>(graph_height * 0.18f);

    plot_width = graph_width - margin_left - margin_right;
    plot_height = graph_height - margin_top - margin_bottom - legend_height;
}

void AngleGraph::initColorGenerator() {
    rng.seed(42); // Fixed seed for reproducible "random" colors
}

cv::Scalar AngleGraph::generateUniqueColor(const std::string& name) {
    // Use preset colors for common angle names
    static const std::unordered_map<std::string, cv::Scalar> common_colors = {
        {"Hip", cv::Scalar(0, 100, 255)},
        {"Knee", cv::Scalar(0, 200, 100)},
        {"Ankle", cv::Scalar(200, 100, 0)},
        {"TrunkLean", cv::Scalar(150, 0, 200)},
        {"Shoulder", cv::Scalar(0, 200, 200)},
        {"Elbow", cv::Scalar(100, 100, 255)}
    };
    
    auto it = common_colors.find(name);
    if (it != common_colors.end()) {
        return it->second;
    }
    
    // Generate deterministic color from name hash
    std::hash<std::string> hasher;
    size_t hash = hasher(name);
    std::mt19937 name_rng(static_cast<unsigned int>(hash));
    std::uniform_int_distribution<int> dist(50, 255); // Avoid very dark colors
    
    return cv::Scalar(dist(name_rng), dist(name_rng), dist(name_rng));
}

// ============================================================================
// Drawing Methods
// ============================================================================
void AngleGraph::drawAxes(cv::Mat& graph) {
    // Y-axis
    cv::line(graph, 
            cv::Point(margin_left, margin_top), 
            cv::Point(margin_left, margin_top + plot_height), 
            cv::Scalar(100, 100, 100), base_line_thickness);
    
    // X-axis
    cv::line(graph, 
            cv::Point(margin_left, margin_top + plot_height), 
            cv::Point(graph_width - margin_right, margin_top + plot_height), 
            cv::Scalar(100, 100, 100), base_line_thickness);
    
    // Y-axis labels (0, 45, 90, 135, 180)
    auto draw_y_label = [&](const std::string& text, float angle_value) {
        int y = margin_top + plot_height - static_cast<int>(angle_value * plot_height / 180.0f);
        cv::putText(graph, text,
                   cv::Point(margin_left - static_cast<int>(base_font_scale * 40), y + static_cast<int>(base_font_scale * 10)),
                   cv::FONT_HERSHEY_DUPLEX, base_font_scale * 1.1,
                   cv::Scalar(30, 30, 30), base_line_thickness + 1);
    };
    for (int a = 0; a <= 180; a += 45) {
        draw_y_label(cv::format("%d°", a), static_cast<float>(a));
    }
    // X-axis label
    cv::putText(graph, "Frames →",
               cv::Point(graph_width - static_cast<int>(base_font_scale * 110), graph_height - margin_bottom + static_cast<int>(base_font_scale * 20)),
               cv::FONT_HERSHEY_DUPLEX, base_font_scale * 1.0,
               cv::Scalar(50, 50, 50), base_line_thickness);
}

void AngleGraph::drawGrid(cv::Mat& graph) {
    // Horizontal grid lines at 45° intervals
    cv::Scalar grid_color(220, 220, 220);
    for (int angle = 45; angle < 180; angle += 45) {
        int y = margin_top + plot_height - static_cast<int>(angle * plot_height / 180.0f);
        cv::line(graph,
                cv::Point(margin_left, y),
                cv::Point(graph_width - margin_right, y),
                grid_color, std::max(1, base_line_thickness / 2));
    }
}

void AngleGraph::drawAngleLines(cv::Mat& graph) {
    if (angle_histories.empty()) return;
    
    float x_step = static_cast<float>(plot_width) / std::max(1, max_history - 1);
    float y_scale = static_cast<float>(plot_height) / 180.0f;
    
    // Draw each angle's polyline
    for (const auto& [name, history] : angle_histories) {
        cv::Scalar color = angle_colors[name];
        std::vector<cv::Point> line_points;
        
        for (size_t i = 0; i < history.size(); ++i) {
            float angle = history[i];
            
            // Skip invalid data (e.g., -1.0f means no detection)
            if (angle < 0) {
                // Draw accumulated line segment before gap
                if (line_points.size() > 1) {
                    cv::polylines(graph, line_points, false, color, base_line_thickness * 2);
                    line_points.clear();
                }
                continue;
            }
            
            int x = margin_left + static_cast<int>(i * x_step);
            int y = margin_top + plot_height - static_cast<int>(angle * y_scale);
            line_points.push_back(cv::Point(x, y));
        }
        
        // Draw remaining segment
        if (line_points.size() > 1) {
            cv::polylines(graph, line_points, false, color, base_line_thickness * 2);
        }
    }
}

void AngleGraph::drawLegend(cv::Mat& graph) {
    int legend_y = margin_top + plot_height + static_cast<int>(base_font_scale * 10);
    int legend_x = margin_left + static_cast<int>(base_font_scale * 10);
    int item_height = static_cast<int>(legend_height * 0.7f); // More vertical space
    int item_width = static_cast<int>(graph_width * 0.22f); // Responsive width
    int swatch_size = static_cast<int>(item_height * 0.6f);
    int label_pad = static_cast<int>(base_font_scale * 10);
    int value_pad = static_cast<int>(base_font_scale * 8); // Less vertical offset
    int spacing_x = static_cast<int>(base_font_scale * 12);
    int spacing_y = static_cast<int>(base_font_scale * 10); // More vertical spacing
    int max_cols = std::max(1, (graph_width - 2 * legend_x) / (item_width + spacing_x));
    // Legend title
    cv::putText(graph, "Angles:",
               cv::Point(legend_x, legend_y - static_cast<int>(base_font_scale * 8)),
               cv::FONT_HERSHEY_DUPLEX, base_font_scale * 1.2,
               cv::Scalar(20, 20, 80), base_line_thickness + 1);
    // Draw each angle's legend entry in a flexbox/grid layout
    int col = 0, row = 0;
    for (const auto& [name, color] : angle_colors) {
        // Skip if no valid data ever added
        auto hist_it = angle_histories.find(name);
        if (hist_it == angle_histories.end()) continue;
        int x = legend_x + col * (item_width + spacing_x);
        int y = legend_y + row * (item_height + spacing_y);
        // Color swatch
        cv::rectangle(graph,
                     cv::Point(x, y),
                     cv::Point(x + swatch_size, y + swatch_size),
                     color, cv::FILLED);
        cv::rectangle(graph,
                     cv::Point(x, y),
                     cv::Point(x + swatch_size, y + swatch_size),
                     cv::Scalar(50, 50, 50), 2);
        // Label (angle name) on first line
        int label_x = x + swatch_size + label_pad;
        int label_y = y + static_cast<int>(swatch_size * 0.9);
        cv::putText(graph, name,
                   cv::Point(label_x, label_y),
                   cv::FONT_HERSHEY_DUPLEX, base_font_scale * 1.0,
                   cv::Scalar(30, 30, 30), base_line_thickness + 1);
        // Current value (if available) on next line, in white
        const auto& history = angle_histories.at(name);
        float latest = -1.0f;
        for (auto it = history.rbegin(); it != history.rend(); ++it) {
            if (*it >= 0) { latest = *it; break; }
        }
        if (latest >= 0) {
            std::string val_str = cv::format("%.0f°", latest);
            int value_x = label_x;
            int value_y = label_y + value_pad + static_cast<int>(base_font_scale * 10);
            cv::putText(graph, val_str,
                       cv::Point(value_x, value_y),
                       cv::FONT_HERSHEY_DUPLEX, base_font_scale * 0.95,
                       cv::Scalar(255, 255, 255), base_line_thickness + 2);
        }
        // Layout management (auto-wrap like flexbox/grid)
        col++;
        if (col >= max_cols) {
            col = 0;
            row++;
        }
    }
}

void AngleGraph::drawTitle(cv::Mat& graph) {
    std::string title = "Joint Angle Analysis";
    int baseline;
    cv::Size text_size = cv::getTextSize(title, cv::FONT_HERSHEY_DUPLEX, 
                                          base_font_scale * 1.3, base_line_thickness + 1, &baseline);
    cv::Point text_pos((graph_width - text_size.width) / 2, margin_top - 10);
    
    // Background for title
    cv::rectangle(graph, 
                 cv::Point(text_pos.x - 10, text_pos.y - text_size.height - 5),
                 cv::Point(text_pos.x + text_size.width + 10, text_pos.y + baseline - 5),
                 cv::Scalar(230, 230, 255), cv::FILLED);
    
    cv::putText(graph, title, text_pos, 
               cv::FONT_HERSHEY_DUPLEX, base_font_scale * 1.3, 
               cv::Scalar(0, 0, 100), base_line_thickness + 1);
}
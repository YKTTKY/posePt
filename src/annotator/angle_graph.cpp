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
          cv::Scalar(0, 100, 255),
          cv::Scalar(0, 200, 100),
          cv::Scalar(200, 100, 0),
          cv::Scalar(150, 0, 200),
          cv::Scalar(0, 200, 200),
          cv::Scalar(100, 100, 255),
          cv::Scalar(200, 150, 0),
          cv::Scalar(255, 100, 100)
      }
{
    calculateLayout(video_width, video_height, graph_width_ratio);
    initColorGenerator();

    // Theme: Dark translucent panel
    bg_color = cv::Scalar(30, 30, 30);    // very dark grey (BGR)

    plot_bg_color = cv::Scalar(50, 50, 50);
    plot_bg_color_translucent = cv::Scalar(80, 80, 80);
    axis_color = cv::Scalar(200, 200, 200);
    grid_color = cv::Scalar(60, 60, 60);
    text_color = cv::Scalar(220, 220, 220);
}

// ============================================================================
// Public Methods
// ============================================================================
void AngleGraph::addData(const std::string& angle_name, float angle_value) {
    if (angle_histories.find(angle_name) == angle_histories.end()) {
        angle_histories[angle_name] = std::deque<float>(max_history, -1.0f);
        if (angle_colors.find(angle_name) == angle_colors.end()) {
            angle_colors[angle_name] = generateUniqueColor(angle_name);
        }
    }

    auto& history = angle_histories[angle_name];
    history.push_back(angle_value);
    if (history.size() > static_cast<size_t>(max_history)) {
        history.pop_front();
    }
}

cv::Mat AngleGraph::draw() {
    // Update subplot grouping
    organizeSubplots();

    // Create canvas with grey-dark background (no alpha channel)
    cv::Mat graph(graph_height, graph_width, CV_8UC3, bg_color);

    // Determine layout proportions
    int header_height = static_cast<int>(graph_height * 0.08f);
    int footer_height = legend_height;
    int plot_area_y_start = header_height;
    int plot_area_height = graph_height - header_height - footer_height;

    // Prepare subplot areas
    cv::Rect lower_plot_area(margin_left, plot_area_y_start,
                             plot_width, static_cast<int>(plot_area_height * 0.68f));
    cv::Rect upper_plot_area(margin_left, lower_plot_area.y + lower_plot_area.height,
                             plot_width, plot_area_height - lower_plot_area.height);

    float lower_max = 190.0f;
    float lower_min = 40.0f;
    float upper_max = 40.0f;
    float upper_min = -10.0f;

    // Draw upper subplot (Hip, Knee angles)
    drawSubplot(graph, upper_plot_area, lower_min, lower_max, upper_histories, false);

    // Draw lower subplot (TrunkLean)
    drawSubplot(graph, lower_plot_area, upper_min, upper_max, lower_histories, true);

    // Draw title
    drawTitle(graph);

    // Draw legend
    drawLegend(graph);

    return graph;
}

void AngleGraph::clear() {
    for (auto& [name, history] : angle_histories) {
        history = std::deque<float>(max_history, -1.0f);
    }
}

// ============================================================================
// Subplot Organization
// ============================================================================
void AngleGraph::organizeSubplots() {
    upper_histories.clear();
    lower_histories.clear();
    for (const auto& [name, history] : angle_histories) {
        if (name == "TrunkLean") {
            lower_histories[name] = history;
        } else {
            upper_histories[name] = history;
        }
    }
}

float AngleGraph::computeAutoScaleMin(const std::map<std::string, std::deque<float>>& histories) const {
    float min_val = std::numeric_limits<float>::max();
    bool has_valid = false;
    for (const auto& [name, history] : histories) {
        for (const auto& v : history) {
            if (v >= 0) {
                min_val = std::min(min_val, v);
                has_valid = true;
            }
        }
    }
    return has_valid ? min_val : 0.0f;
}

float AngleGraph::computeAutoScaleMax(const std::map<std::string, std::deque<float>>& histories) const {
    float max_val = std::numeric_limits<float>::lowest();
    bool has_valid = false;
    for (const auto& [name, history] : histories) {
        for (const auto& v : history) {
            if (v >= 0) {
                max_val = std::max(max_val, v);
                has_valid = true;
            }
        }
    }
    return has_valid ? max_val : 180.0f;
}

// ============================================================================
// Layout & Color Initialization
// ============================================================================
void AngleGraph::calculateLayout(int video_width, int video_height, float graph_width_ratio) {
    graph_width = std::max(300, static_cast<int>(video_width * std::max(graph_width_ratio, 0.35f)));
    graph_height = video_height;

    float font_by_height = static_cast<float>(graph_height) / 600.0f;
    float font_by_width = static_cast<float>(graph_width) / 900.0f;
    base_font_scale = std::clamp((font_by_height + font_by_width) / 2.0f, 0.39f, 0.75f); // thinner font
    base_line_thickness = std::max(1, static_cast<int>(std::min(graph_height, graph_width) / 400.0f)); // thinner lines

    margin_left = static_cast<int>(graph_width * 0.13f);
    margin_right = static_cast<int>(graph_width * 0.04f);
    margin_top = static_cast<int>(graph_height * 0.06f);
    margin_bottom = static_cast<int>(graph_height * 0.06f);
    legend_height = static_cast<int>(graph_height * 0.14f);

    plot_width = graph_width - margin_left - margin_right;
    plot_height = graph_height - margin_top - margin_bottom - legend_height;
}

void AngleGraph::initColorGenerator() {
    rng.seed(42);
}

cv::Scalar AngleGraph::generateUniqueColor(const std::string& name) {
    static const std::unordered_map<std::string, cv::Scalar> common_colors = {
        {"Hip_R", cv::Scalar(0, 100, 255)},     // Red-Orange
        {"Knee_R", cv::Scalar(0, 200, 100)},    // Green
        {"Hip_L", cv::Scalar(200, 100, 0)},     // Orange
        {"Knee_L", cv::Scalar(150, 0, 200)},    // Purple
        {"TrunkLean", cv::Scalar(0, 200, 200)} // Cyan
    };

    auto it = common_colors.find(name);
    if (it != common_colors.end()) {
        return it->second;
    }

    std::hash<std::string> hasher;
    size_t hash = hasher(name);
    std::mt19937 name_rng(static_cast<unsigned int>(hash));
    std::uniform_int_distribution<int> dist(80, 230);
    return cv::Scalar(dist(name_rng), dist(name_rng), dist(name_rng));
}

std::string AngleGraph::getDisplayName(const std::string& internal_name) const {
    static const std::unordered_map<std::string, std::string> name_map = {
        {"Hip_R", "Right Hip"},
        {"Knee_R", "Right Knee"},
        {"Hip_L", "Left Hip"},
        {"Knee_L", "Left Knee"},
        {"TrunkLean", "Trunk Lean"}
    };
    auto it = name_map.find(internal_name);
    return (it != name_map.end()) ? it->second : internal_name;
}

// ============================================================================
// Drawing Methods
// ============================================================================

void AngleGraph::drawSubplot(cv::Mat& graph, const cv::Rect& plot_area,
                             float y_min, float y_max,
                             const std::map<std::string, std::deque<float>>& histories,
                             bool draw_x_label) {
    drawSubplotBox(graph, plot_area);
    drawAxes(graph, plot_area, y_min, y_max, draw_x_label);
    drawGrid(graph, plot_area, y_min, y_max);
    drawAngleLines(graph, plot_area, y_min, y_max, histories);
}

void AngleGraph::drawSubplotBox(cv::Mat& graph, const cv::Rect& plot_area) {
    // Subtle background for plot area
    cv::rectangle(graph, plot_area, plot_bg_color, cv::FILLED);
    cv::rectangle(graph, plot_area, cv::Scalar(100, 100, 100), 1);
}

void AngleGraph::drawAxes(cv::Mat& graph, const cv::Rect& plot_area, float y_min, float y_max, bool draw_x_label) {
    // X & Y axes
    cv::line(graph,
             cv::Point(plot_area.x, plot_area.y),
             cv::Point(plot_area.x, plot_area.y + plot_area.height),
             axis_color, base_line_thickness);
    cv::line(graph,
             cv::Point(plot_area.x, plot_area.y + plot_area.height),
             cv::Point(plot_area.x + plot_area.width, plot_area.y + plot_area.height),
             axis_color, base_line_thickness);

    // Y-axis labels (every 45 degrees)
    float y_range = y_max - y_min;
    // Simplify: show just min, mid, max or 3-4 labels
    std::vector<float> labels_to_show;
    if (y_max - y_min > 100) {
        labels_to_show = {y_min, (y_min + y_max) / 2.0f, y_max};
    } else {
        labels_to_show = {y_min, (y_min + y_max) / 2.0f, y_max};
    }

    for (float val : labels_to_show) {
        // Clamp to range
        float v = std::clamp(val, y_min, y_max);
        int y = plot_area.y + plot_area.height - static_cast<int>((v - y_min) / y_range * plot_area.height);
        std::string label_str = cv::format("%.0f", v);
        cv::putText(graph, label_str,
                    cv::Point(plot_area.x - static_cast<int>(base_font_scale * 38), y + static_cast<int>(base_font_scale * 5)),
                    cv::FONT_HERSHEY_DUPLEX, base_font_scale * 0.85f,
                    text_color, base_line_thickness);
    }

    // X-axis label
    if (draw_x_label) {
        cv::putText(graph, "Frames ->",
                    cv::Point(plot_area.x + plot_area.width - static_cast<int>(base_font_scale * 90),
                              plot_area.y + plot_area.height + static_cast<int>(base_font_scale * 20)),
                    cv::FONT_HERSHEY_DUPLEX, base_font_scale * 0.9f,
                    text_color, base_line_thickness);
    }

    // Subplot label (e.g., "Lower Body" or "Trunk")
    cv::putText(graph, (y_max > 100) ? "Lower Body" : "Trunk Lean",
                cv::Point(plot_area.x + static_cast<int>(base_font_scale * 8),
                          plot_area.y + static_cast<int>(base_font_scale * 18)),
                cv::FONT_HERSHEY_DUPLEX, base_font_scale * 0.9f,
                cv::Scalar(255, 255, 255), base_line_thickness);
}

void AngleGraph::drawGrid(cv::Mat& graph, const cv::Rect& plot_area, float y_min, float y_max) {
    float y_range = y_max - y_min;
    if (y_range <= 0) return;

    int num_lines = 4;
    for (int i = 1; i < num_lines; ++i) {
        float val = y_min + (y_range * i) / num_lines;
        int y = plot_area.y + plot_area.height - static_cast<int>((val - y_min) / y_range * plot_area.height);
        cv::line(graph,
                 cv::Point(plot_area.x, y),
                 cv::Point(plot_area.x + plot_area.width, y),
                 grid_color, std::max(1, base_line_thickness / 2));
    }
}

void AngleGraph::drawAngleLines(cv::Mat& graph, const cv::Rect& plot_area,
                                float y_min, float y_max,
                                const std::map<std::string, std::deque<float>>& histories) {
    if (histories.empty()) return;

    float y_range = y_max - y_min;
    if (y_range <= 0) return;

    float x_step = static_cast<float>(plot_area.width) / std::max(1, max_history - 1);
    float y_scale = static_cast<float>(plot_area.height) / y_range;

    for (const auto& [name, history] : histories) {
        auto color_it = angle_colors.find(name);
        cv::Scalar color = (color_it != angle_colors.end()) ? color_it->second : cv::Scalar(200, 200, 200);

        std::vector<cv::Point> line_points;
        for (size_t i = 0; i < history.size(); ++i) {
            float angle = history[i];
            if (angle < 0) {
                if (line_points.size() > 1) {
                    cv::polylines(graph, line_points, false, color, base_line_thickness * 2 + 1);
                }
                line_points.clear();
                continue;
            }
            float clamped_angle = std::clamp(angle, y_min, y_max);
            int x = plot_area.x + static_cast<int>(i * x_step);
            int y = plot_area.y + plot_area.height - static_cast<int>((clamped_angle - y_min) * y_scale);
            line_points.emplace_back(x, y);
        }
        if (line_points.size() > 1) {
            cv::polylines(graph, line_points, false, color, base_line_thickness * 2 + 1);
        }
    }
}

void AngleGraph::drawLegend(cv::Mat& graph) {
    // Gather items to display in legend (expected: 5)
    std::vector<std::tuple<std::string, cv::Scalar, float>> items;
    for (const auto& [name, color] : angle_colors) {
        auto hist_it = angle_histories.find(name);
        if (hist_it == angle_histories.end()) continue;
        float latest = -1.0f;
        const auto& history = hist_it->second;
        for (auto it = history.rbegin(); it != history.rend(); ++it) {
            if (*it >= 0) { latest = *it; break; }
        }
        items.push_back({name, color, latest});
    }
    // Order: 3 on top, 2 on bottom
    const int n_items = (int)items.size();
    const int top_row = 3, bot_row = 2;
    const int n_rows = 2;
    if (n_items == 0) return;

    // Font scaling/thinning
    float legend_font_scale = base_font_scale * 0.72f;
    int legend_line_thick = std::max(1, base_line_thickness / 2);

    // Swatch & padding
    int swatch_w = (int)(legend_font_scale * 15);
    int swatch_h = (int)(legend_font_scale * 11);
    int swatch_pad = (int)(legend_font_scale * 7);
    int item_pad = (int)(legend_font_scale * 18);

    // Compose per-item info (measure each)
    using legend_entry = struct { std::string label, val; cv::Scalar color; int width; };
    std::vector<legend_entry> entries;
    for (const auto& tup : items) {
        std::string name = std::get<0>(tup);
        cv::Scalar color = std::get<1>(tup);
        float latest = std::get<2>(tup);
        std::string label = getDisplayName(name);
        std::string val = (latest >= 0) ? cv::format("%.1f deg", latest) : "--";
        int width = swatch_w + swatch_pad +
            cv::getTextSize(label, cv::FONT_HERSHEY_DUPLEX, legend_font_scale, legend_line_thick, 0).width +
            swatch_pad + cv::getTextSize(val, cv::FONT_HERSHEY_DUPLEX, legend_font_scale*0.9, legend_line_thick, 0).width + item_pad;
        entries.push_back({label, val, color, width});
    }
    // Compute row widths
    int top_width = 0, bot_width = 0;
    for (int i = 0; i < std::min(n_items, top_row); ++i) top_width += entries[i].width;
    for (int i = top_row; i < n_items; ++i) bot_width += entries[i].width;
    int legend_block_w = std::max(top_width, bot_width);
    int legend_block_h = swatch_h * 2 + swatch_pad * 6;
    // Center block horizontally
    int block_x = (graph_width - legend_block_w) / 2;
    int block_y = graph_height - legend_height + (legend_height - legend_block_h) / 2;
    // Draw background semi-transparent legend block
    cv::rectangle(graph,
        cv::Rect(block_x, block_y, legend_block_w, legend_block_h),
        cv::Scalar(40, 40, 50, 200), cv::FILLED);
    // Draw rounded border (cosmetic, optional)
    cv::rectangle(graph,
        cv::Rect(block_x, block_y, legend_block_w, legend_block_h),
        cv::Scalar(90, 90, 120, 200), 1);
    // Draw Top Row (3 items)
    int x = block_x, y = block_y + swatch_pad;
    for (int i = 0; i < std::min(n_items, top_row); ++i) {
        // Swatch
        cv::rectangle(graph, cv::Rect(x, y, swatch_w, swatch_h), entries[i].color, cv::FILLED);
        cv::rectangle(graph, cv::Rect(x, y, swatch_w, swatch_h), cv::Scalar(190, 190, 190), 1);
        // Label
        int lx = x + swatch_w + swatch_pad;
        int ly = y + swatch_h - 2;
        cv::putText(graph, entries[i].label, cv::Point(lx, ly),
            cv::FONT_HERSHEY_DUPLEX, legend_font_scale, text_color, legend_line_thick);
        // Value
        int vx = lx + cv::getTextSize(entries[i].label, cv::FONT_HERSHEY_DUPLEX, legend_font_scale, legend_line_thick, 0).width + swatch_pad;
        cv::putText(graph, entries[i].val, cv::Point(vx, ly),
            cv::FONT_HERSHEY_DUPLEX, legend_font_scale * 0.9, cv::Scalar(200, 200, 200), legend_line_thick);
        x += entries[i].width;
    }
    // Draw Bottom Row (2 items)
    x = block_x; y += swatch_h + swatch_pad * 2;
    for (int i = top_row; i < n_items; ++i) {
        cv::rectangle(graph, cv::Rect(x, y, swatch_w, swatch_h), entries[i].color, cv::FILLED);
        cv::rectangle(graph, cv::Rect(x, y, swatch_w, swatch_h), cv::Scalar(190, 190, 190), 1);
        int lx = x + swatch_w + swatch_pad;
        int ly = y + swatch_h - 2;
        cv::putText(graph, entries[i].label, cv::Point(lx, ly),
            cv::FONT_HERSHEY_DUPLEX, legend_font_scale, text_color, legend_line_thick);
        int vx = lx + cv::getTextSize(entries[i].label, cv::FONT_HERSHEY_DUPLEX, legend_font_scale, legend_line_thick, 0).width + swatch_pad;
        cv::putText(graph, entries[i].val, cv::Point(vx, ly),
            cv::FONT_HERSHEY_DUPLEX, legend_font_scale * 0.9, cv::Scalar(200, 200, 200), legend_line_thick);
        x += entries[i].width;
    }
}

void AngleGraph::drawTitle(cv::Mat& graph) {
    std::string title_text = "Joint Angle Analysis";
    int baseline = 0;
    cv::Size text_size = cv::getTextSize(title_text, cv::FONT_HERSHEY_DUPLEX,
                                         base_font_scale * 1.1f, base_line_thickness + 1, &baseline);
    int title_x = (graph_width - text_size.width) / 2;
    int title_y = margin_top + static_cast<int>(base_font_scale * 18);

    // Draw background pill
    int padding = static_cast<int>(base_font_scale * 8);
    cv::rectangle(graph,
                  cv::Point(title_x - padding, title_y - text_size.height - padding / 2),
                  cv::Point(title_x + text_size.width + padding, title_y + baseline + padding / 2),
                  cv::Scalar(60, 60, 80), cv::FILLED);
    cv::rectangle(graph,
                  cv::Point(title_x - padding, title_y - text_size.height - padding / 2),
                  cv::Point(title_x + text_size.width + padding, title_y + baseline + padding / 2),
                  cv::Scalar(120, 120, 180), 1);

    cv::putText(graph, title_text, cv::Point(title_x, title_y),
                cv::FONT_HERSHEY_DUPLEX, base_font_scale * 1.1f,
                cv::Scalar(240, 240, 240), base_line_thickness + 1);
}

#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>

// 相机内参和畸变系数（固定参数）
cv::Mat cameraMatrix = (cv::Mat_<double>(3, 3) <<
    928.130989, 0, 377.572945,
    0, 930.138391, 283.892859,
    0, 0, 1.0
);
cv::Mat distCoeffs = (cv::Mat_<double>(5, 1) <<
    -0.254433647, 0.569431382, 0.00365405229, -0.00109433818, -1.33846840
);

// 装甲板实际尺寸（单位：mm）
const float ARMOR_WIDTH = 130.0f;   // 两灯条间距（宽）
const float ARMOR_HEIGHT = 50.0f;  // 灯条高度（高）

// 灯条类：存储轮廓、端点和长度
class LightBar {
public:
    std::vector<cv::Point> contour;
    cv::Point2f top, bottom;  // 上下端点
    float length;             // 灯条长度

    LightBar(const std::vector<cv::Point>& cnt) {
        contour = cnt;
        cv::RotatedRect rect = cv::minAreaRect(contour);
        cv::Point2f pts[4];
        rect.points(pts);
        
        float maxDist = 0;
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                float dist = cv::norm(pts[i] - pts[j]);
                if (dist > maxDist) {
                    maxDist = dist;
                    top = pts[i];
                    bottom = pts[j];
                }
            }
        }
        if (top.y > bottom.y) std::swap(top, bottom);
        length = maxDist;
    }
};

// 装甲板类：存储一对灯条和四个端点
class ArmorPlate {
public:
    LightBar left, right;
    cv::Point2f pts[4];  // 端点顺序：左灯上、左灯下、右灯下、右灯上

    ArmorPlate(const LightBar& l, const LightBar& r) : left(l), right(r) {
        pts[0] = left.top;
        pts[1] = left.bottom;
        pts[2] = right.bottom;
        pts[3] = right.top;
    }
};

void draw3DCoordinate(cv::Mat& img, const cv::Mat& rvec, const cv::Mat& tvec, 
                     const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs, float length = 50) {
    // 世界坐标系下的坐标轴端点（原点在装甲板中心）
    std::vector<cv::Point3f> axisPoints = {
        cv::Point3f(0, 0, 0),         // 原点（装甲板中心）
        cv::Point3f(-length, -length, 0),    // X轴（左下）
        cv::Point3f(length, 0, 0),    // Y轴（右）
        cv::Point3f(0, length, 0)     // Z轴（上）
    };
    std::vector<cv::Point2f> imgPoints;

    // 投影3D点到图像平面
    cv::projectPoints(axisPoints, rvec, tvec, cameraMatrix, distCoeffs, imgPoints);

    // 绘制坐标轴
    cv::line(img, imgPoints[0], imgPoints[1], cv::Scalar(255, 0, 0), 2);  // 红X轴（左下）
    cv::line(img, imgPoints[0], imgPoints[2], cv::Scalar(0, 255, 0), 2);  // 绿Y轴（右）
    cv::line(img, imgPoints[0], imgPoints[3], cv::Scalar(0, 0, 255), 2);  // 蓝Z轴（上）

    // 标记轴名称
    cv::putText(img, "Z", imgPoints[1], cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 0, 0), 2);
    cv::putText(img, "Y", imgPoints[2], cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);
    cv::putText(img, "X", imgPoints[3], cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 2);
}

int main() {
    // 打开视频
    std::string videoPath = "装甲板视频.avi";
    cv::VideoCapture cap(videoPath);
    if (!cap.isOpened()) {
        std::cout << "错误：无法打开视频/摄像头！" << std::endl;
        return -1;
    }

    // 创建显示窗口
    cv::namedWindow("Armor Detection", cv::WINDOW_AUTOSIZE);

    cv::Mat frame;
    while (true) {
        // 读取视频帧
        cap >> frame;
        if (frame.empty()) {
            std::cout << "视频结束或读取失败！" << std::endl;
            break;
        }

        // 1. 图像预处理：提取红色灯条
        cv::Mat redChannel, binary;
        cv::extractChannel(frame, redChannel, 2);  // 提取红色通道
        cv::threshold(redChannel, binary, 75, 255, cv::THRESH_BINARY);

         // 2. 轮廓检测与灯条筛选
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        std::vector<LightBar> lightBars;
        for (const auto& cnt : contours) {
            if (cnt.size() < 4 || cv::contourArea(cnt) < 3) continue;  // 过滤小轮廓
            LightBar bar(cnt);
            // 灯条筛选条件
            if (bar.length > ARMOR_HEIGHT * 0.3 && bar.length < ARMOR_HEIGHT * 1.5) {
                cv::Rect bbox = cv::boundingRect(bar.contour);
                float aspectRatio = bar.length / std::min(bbox.width, bbox.height);
                if (aspectRatio > 2) {
                    lightBars.push_back(bar);
                }
            }
        }

        // 3. 装甲板匹配（修复间距判断逻辑）
        std::vector<ArmorPlate> armorPlates;
        for (size_t i = 0; i < lightBars.size(); ++i) {
            for (size_t j = i + 1; j < lightBars.size(); ++j) {
                LightBar l = lightBars[i];
                LightBar r = lightBars[j];
                

                // 条件：间距
                float centerXL = (l.top.x + l.bottom.x) / 2;
                float centerXR = (r.top.x + r.bottom.x) / 2;
                float horizontalDist = std::abs(centerXL - centerXR);
                if (horizontalDist < ARMOR_WIDTH * 0.3 ) continue;

                if (centerXL > centerXR) std::swap(l, r);

                armorPlates.emplace_back(l, r);
            }
        }
        // 4. PnP解算与坐标轴绘制（原点为装甲板中心）
        for (const auto& armor : armorPlates) {
            // 绘制装甲板边框
            for (int i = 0; i < 4; ++i) {
                cv::line(frame, armor.pts[i], armor.pts[(i+1)%4], cv::Scalar(0, 255, 255), 2);
            }

            // 装甲板世界坐标系点（原点为中心）
            // 计算逻辑：以装甲板中心为(0,0,0)，向左/右偏移宽度的一半，向上/下偏移高度的一半
            std::vector<cv::Point3f> objectPoints = {
                cv::Point3f(-ARMOR_WIDTH/2, -ARMOR_HEIGHT/2, 0),  // 左灯条上端点（中心左移+上移）
                cv::Point3f(-ARMOR_WIDTH/2,  ARMOR_HEIGHT/2, 0),  // 左灯条下端点（中心左移+下移）
                cv::Point3f( ARMOR_WIDTH/2,  ARMOR_HEIGHT/2, 0),  // 右灯条下端点（中心右移+下移）
                cv::Point3f( ARMOR_WIDTH/2, -ARMOR_HEIGHT/2, 0)   // 右灯条上端点（中心右移+上移）
            };
            std::vector<cv::Point2f> imagePoints(armor.pts, armor.pts + 4);

            // PnP解算（基于新原点）
            cv::Mat rvec, tvec;
            cv::solvePnP(objectPoints, imagePoints, cameraMatrix, distCoeffs, rvec, tvec);

            // 绘制3D坐标轴（原点在装甲板中心）
            draw3DCoordinate(frame, rvec, tvec, cameraMatrix, distCoeffs, 50);


        }

        // 显示结果
        cv::imshow("Armor Detection", frame);
        if (cv::waitKey(400) == 'q') break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
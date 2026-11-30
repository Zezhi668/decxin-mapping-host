// Native save regression: cleaning a foreign observation can remove the point
// from its owning map. Both the map walk and the observation walk must survive.
#include "Map.h"
#include "MapPoint.h"
#include "KeyFrame.h"
#include "Frame.h"
#include "ORBextractor.h"
#include "CameraModels/Pinhole.h"
#include <memory>
#include <iostream>
#include <stdexcept>

using namespace ORB_SLAM3;

static void require(bool condition, const char* explanation) {
    if(!condition) throw std::runtime_error(explanation);
}

int main() {
    try {
        Map map(0), foreign(1);
        cv::setNumThreads(1);
        cv::Mat left(512,640,CV_8U), right(left.size(), CV_8U, cv::Scalar(0));
        cv::RNG random(20261009);
        random.fill(left, cv::RNG::UNIFORM, 0, 256);
        left.colRange(12,640).copyTo(right.colRange(0,628));
        ORBextractor extractor_left(600, 1.2f, 1, 20, 7), extractor_right(600, 1.2f, 1, 20, 7);
        Pinhole camera({401.3648f,401.3648f,320.f,256.f});
        cv::Mat intrinsics = (cv::Mat_<float>(3,3) << 401.3648f,0.f,320.f,0.f,401.3648f,256.f,0.f,0.f,1.f);
        cv::Mat distortion = cv::Mat::zeros(4,1,CV_32F);
        cv::Mat rgb; cv::cvtColor(left, rgb, cv::COLOR_GRAY2RGB); rgb.convertTo(rgb, CV_32FC3, 1./255.);
        Frame frame(left, right, rgb, rgb, 1.0, &extractor_left, &extractor_right, nullptr,
                    intrinsics, distortion, 26.40835f, 2.63185f, &camera);
        frame.mpImuPreintegrated = nullptr;
        frame.SetPose(Sophus::SE3f());
        KeyFrame origin(frame, &map, nullptr), outsider(frame, &foreign, nullptr);
        map.AddKeyFrame(&origin);
        std::vector<std::unique_ptr<MapPoint>> points;
        for(int i=0; i<128; ++i) {
            points.emplace_back(new MapPoint(Eigen::Vector3f(0,0,1), Eigen::Vector3f(.4,.5,.6), &outsider, &map));
            points.back()->AddObservation(&outsider, 0);
            map.AddMapPoint(points.back().get());
        }
        std::set<GeometricCamera*> cameras{&camera};
        map.PreSave(cameras);
        require(map.MapPointsInMap() == 0, "Foreign-only points survived save cleanup");
        require(map.KeyFramesInMap() == 1, "Save cleanup removed the valid origin keyframe");
        for(const auto& point : points) {
            require(point->isBad(), "Foreign-only point was not discarded");
            require(point->GetReferenceKeyFrame() == nullptr, "Last-observation removal left a dangling reference");
        }
        // The point-level exporter also cleans observations when called directly.
        MapPoint direct(Eigen::Vector3f(0,0,1), Eigen::Vector3f(.4,.5,.6), &outsider, &map);
        direct.AddObservation(&outsider, 0);
        map.AddMapPoint(&direct);
        std::set<KeyFrame*> keyframes{&origin};
        std::set<MapPoint*> members{&direct};
        direct.PreSave(keyframes, members);
        require(direct.isBad() && map.MapPointsInMap() == 0,
                "Point save did not safely discard an excluded observation");
        std::cout << "PASS: native atlas cleanup, removed set nodes, empty observations and valid origin\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

#pragma once
#include "ORB-SLAM3/include/System.h"
#include "ORB-SLAM3/include/Atlas.h"
#include "ORB-SLAM3/include/Map.h"
#include "ORB-SLAM3/include/KeyFrame.h"
#include "ORB-SLAM3/include/MapPoint.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <memory>

inline void exportNativeMaps(const std::shared_ptr<ORB_SLAM3::System>& slam, const std::filesystem::path& output) {
    // Serialization cleans excluded observations. Export the surviving native
    // geometry afterward so metadata and PCD agree with the reusable atlas.
    slam->SaveAtlasToConfiguredFile();
    std::ofstream manifest(output/"NativeMaps.json");
    manifest<<"{\"pose_convention\":\"T_native_map_rectified_left_optical\",\"maps\":[";
    bool first=true;
    for(auto* map:slam->getAtlas()->GetAllMaps()) {
        std::unique_lock<std::mutex> lock(map->mMutexMapUpdate);
        auto kfs=map->GetAllKeyFrames();
        kfs.erase(std::remove_if(kfs.begin(),kfs.end(),[](auto* k){return !k||k->isBad();}),kfs.end());
        std::sort(kfs.begin(),kfs.end(),[](auto* a,auto* b){return a->mTimeStamp<b->mTimeStamp;});
        auto points=map->GetAllMapPoints();
        points.erase(std::remove_if(points.begin(),points.end(),[](auto* p){return !p||p->isBad()||!p->GetWorldPos().allFinite();}),points.end());
        const std::string stem="map_"+std::to_string(map->GetId())+"_"+std::to_string(map->GetInitKFid());
        std::ofstream trajectory(output/(stem+"_KeyFrameTrajectory.txt"));
        trajectory<<std::fixed<<std::setprecision(9);
        for(auto* kf:kfs) {
            const auto Twc=kf->GetPoseInverse();
            const auto p=Twc.translation(); const auto q=Twc.unit_quaternion();
            trajectory<<kf->mTimeStamp<<' '<<p.x()<<' '<<p.y()<<' '<<p.z()<<' '
                      <<q.x()<<' '<<q.y()<<' '<<q.z()<<' '<<q.w()<<'\n';
        }
        std::ofstream cloud(output/(stem+"_sparse.pcd"));
        cloud<<"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH "
             <<points.size()<<"\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS "<<points.size()<<"\nDATA ascii\n"<<std::setprecision(9);
        for(auto* point:points) {const auto p=point->GetWorldPos();cloud<<p.x()<<' '<<p.y()<<' '<<p.z()<<'\n';}
        if(!first)manifest<<',';first=false;
        manifest<<"{\"map_id\":"<<map->GetId()<<",\"init_kf_id\":"<<map->GetInitKFid()
                <<",\"keyframes\":"<<kfs.size()<<",\"points\":"<<points.size()
                <<",\"imu_initialized\":"<<(map->isImuInitialized()?"true":"false")<<'}';
    }
    manifest<<"]}\n";
}

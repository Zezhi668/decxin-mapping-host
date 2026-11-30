// DECXIN offline integration for the official Photo-SLAM ORB-SLAM3/3DGS stack.
// Input images are rectified once by export_decxin_photoslam.py. Camera stamps
// already include Camera.timeshift; original IMU stamps and axes are preserved.
#include <torch/torch.h>
#include "ORB-SLAM3/include/System.h"
#include "ORB-SLAM3/include/Atlas.h"
#include "ORB-SLAM3/include/Map.h"
#include "ORB-SLAM3/include/KeyFrame.h"
#include "ORB-SLAM3/include/MapPoint.h"
#include "ORB-SLAM3/include/LocalMapping.h"
#include "ORB-SLAM3/include/LoopClosing.h"
#include "include/gaussian_mapper.h"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;
struct Exposure { int64_t stamp; fs::path left, right; };
struct Measurement { int64_t stamp; float gx, gy, gz, ax, ay, az; };

std::vector<std::string> fields(std::string line) {
    if (!line.empty() && line.back()=='\r') line.pop_back();
    std::istringstream stream(line); std::string field; std::vector<std::string> result;
    while(std::getline(stream,field,',')) result.push_back(field);
    return result;
}

template<class Check>
void waitUntil(Check ready, const std::string& description) {
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(180);
    while(!ready()) {
        if(std::chrono::steady_clock::now()>deadline) throw std::runtime_error("Timeout waiting for "+description);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

#include "export_native_maps.hpp"

int main(int argc,char** argv) {
    if(argc==2 && std::string(argv[1])=="--help") {
        std::cout<<"Usage: decxin_stereo_inertial VOCAB DATASET GAUSSIAN_YAML NEW_OUTPUT [--frontend-only] [--stereo-only]\n";
        return 0;
    }
    if(argc<5 || argc>7) {std::cerr<<"Use --help for usage\n";return 2;}
    try {
        bool frontend_only=false,use_imu=true;
        for(int i=5;i<argc;++i) {
            if(std::string(argv[i])=="--frontend-only")frontend_only=true;
            else if(std::string(argv[i])=="--stereo-only")use_imu=false;
            else throw std::runtime_error("Unknown option");
        }
        const fs::path vocab=fs::absolute(argv[1]), dataset=fs::absolute(argv[2]);
        const fs::path gaussian_config=fs::absolute(argv[3]), output=fs::absolute(argv[4]);
        if(fs::exists(output))throw std::runtime_error("Output directory must be new");
        if(!torch::cuda::is_available() || cv::cuda::getCudaEnabledDeviceCount()<1)
            throw std::runtime_error("Both LibTorch CUDA and OpenCV CUDA are required");
        std::ifstream images(dataset/"stereo.csv"), imu_file(dataset/"imu.csv");
        if(!images||!imu_file)throw std::runtime_error("Missing stereo.csv or imu.csv");
        std::string line;std::getline(images,line);
        std::vector<Exposure> exposures;
        while(std::getline(images,line)) {
            auto f=fields(line);if(f.size()!=4)throw std::runtime_error("Malformed stereo CSV");
            exposures.push_back({std::stoll(f[0]),dataset/f[1],dataset/f[2]});
        }
        std::vector<Measurement> imus;std::getline(imu_file,line);
        while(std::getline(imu_file,line)) {
            auto f=fields(line);if(f.size()!=7)throw std::runtime_error("Malformed IMU CSV");
            imus.push_back({std::stoll(f[0]),std::stof(f[1]),std::stof(f[2]),std::stof(f[3]),
                           std::stof(f[4]),std::stof(f[5]),std::stof(f[6])});
        }
        if(exposures.empty()||imus.empty())throw std::runtime_error("Empty sensor stream");
        for(size_t i=1;i<exposures.size();++i)if(exposures[i].stamp<=exposures[i-1].stamp)throw std::runtime_error("Reordered images");
        for(size_t i=1;i<imus.size();++i)if(imus[i].stamp<=imus[i-1].stamp)throw std::runtime_error("Reordered IMU");
        if(imus.front().stamp>=exposures.front().stamp||imus.back().stamp<=exposures.back().stamp)
            throw std::runtime_error("Require IMU coverage before/after images");
        fs::create_directories(output);fs::current_path(output);
        fs::copy_file(dataset/"export_manifest.json",output/"InputManifest.json");
        auto slam=std::make_shared<ORB_SLAM3::System>(vocab.string(),(dataset/"orbslam3.yaml").string(),
            use_imu?ORB_SLAM3::System::IMU_STEREO:ORB_SLAM3::System::STEREO);
        std::shared_ptr<GaussianMapper> mapper;
        if(!frontend_only)mapper=std::make_shared<GaussianMapper>(slam,gaussian_config,output,0,torch::kCUDA);
        cv::FileStorage settings(gaussian_config.string(),cv::FileStorage::READ);
        const int min_kfs=static_cast<int>(settings["Mapper.min_num_initial_map_kfs"]);
        settings.release();
        std::thread training;std::atomic<bool> mapper_failed{false};std::exception_ptr mapper_error;
        std::ofstream health(output/"TrackingHealth.csv");
        health<<"stamp_ns,state,map_id,init_kf_id,keyframes,imu_initialized,tracking_ms\n";
        size_t imu_index=0;
        try {
            for(size_t index=0;index<exposures.size();++index) {
                if(mapper_failed)break;
                const auto& exposure=exposures[index];
                const auto begin=std::chrono::steady_clock::now();
                cv::Mat left=cv::imread(exposure.left.string()),right=cv::imread(exposure.right.string());
                if(left.empty()||right.empty())throw std::runtime_error("Missing stereo exposure");
                std::vector<ORB_SLAM3::IMU::Point> batch;
                while(imu_index<imus.size()&&imus[imu_index].stamp<=exposure.stamp) {
                    const auto& m=imus[imu_index++];
                    if(use_imu)batch.emplace_back(m.ax,m.ay,m.az,m.gx,m.gy,m.gz,m.stamp*1e-9);
                }
                slam->TrackStereo(left,right,exposure.stamp*1e-9,batch,exposure.left.string());
                auto* map=slam->getAtlas()->GetCurrentMap();
                const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                health<<exposure.stamp<<','<<slam->GetTrackingState()<<','<<map->GetId()<<','<<map->GetInitKFid()
                      <<','<<map->KeyFramesInMap()<<','<<map->isImuInitialized()<<','<<elapsed<<'\n';
                // Start only after a usable sparse model exists. Tiny smoke
                // recordings can still export an atlas without training 3DGS.
                if(mapper && !training.joinable() && int(slam->GetNumKeyframes())>=min_kfs) {
                    training=std::thread([&]{try{mapper->run();}catch(...){mapper_error=std::current_exception();mapper_failed=true;}});
                }
                if(frontend_only)slam->getAtlas()->clearMappingOperation();
                if((index+1)%100==0)std::cout<<"Tracked "<<index+1<<'/'<<exposures.size()<<std::endl;
                // Preserve recorded pacing so LocalMapping and GaussianMapper
                // process every frame without offline playback starving them.
                if(index+1<exposures.size()) {
                    const auto interval=std::chrono::nanoseconds(exposures[index+1].stamp-exposure.stamp);
                    std::this_thread::sleep_until(begin+interval);
                }
            }
            // Finish native optimization before signalling Gaussian shutdown.
            slam->getLocalMapper()->RequestFinish();slam->getLoopCloser()->RequestFinish();
            waitUntil([&]{return slam->getLocalMapper()->isFinished()&&slam->getLoopCloser()->isFinished()
                                 &&!slam->getLoopCloser()->isRunningGBA();},"native mapping workers");
            if(training.joinable()&&!mapper_failed)
                waitUntil([&]{return mapper_failed||!slam->getAtlas()->hasMappingOperation();},"final Gaussian updates");
            slam->Shutdown();
            if(training.joinable())training.join();
            exportNativeMaps(slam,output);
            if(mapper_error)std::rethrow_exception(mapper_error);
            std::ofstream report(output/"RunStatus.json");
            const bool trained=mapper && mapper->getIteration()>0;
            report<<"{\"stereo_inertial\":"<<(use_imu?"true":"false")<<",\"gaussian_trained\":"<<(trained?"true":"false")
                  <<",\"gaussian_iterations\":"<<(mapper?mapper->getIteration():0)<<",\"frames\":"<<exposures.size()<<"}\n";
            std::cout<<"Native atlas and per-map geometry saved to "<<output<<std::endl;
            return (trained||frontend_only)?0:3;
        } catch(...) {
            slam->Shutdown();if(training.joinable())training.join();throw;
        }
    } catch(const std::exception& e) {std::cerr<<"DECXIN mapper: "<<e.what()<<'\n';return 1;}
}

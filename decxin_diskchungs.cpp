// Offline DiskChunGS pass using final native ORB-SLAM3 stereo/IMU poses.
// All input camera poses are Twc; DiskChunGS consumes their inverse Tcw.
#include "include/gaussian_mapper.h"
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
namespace fs=std::filesystem;
class OfflineMapper : public GaussianMapper {
 public:
    using GaussianMapper::GaussianMapper;
    using GaussianMapper::opt_params_;
    using GaussianMapper::saveTotalGaussians;
    using GaussianMapper::writeTrainingMetricsCSV;
};
struct Exposure {fs::path left,right;};
static Json::Value readJson(const fs::path& path) {
    std::ifstream in(path); Json::Value value;
    if(!in || !(in>>value))throw std::runtime_error("Invalid JSON: "+path.string());
    return value;
}
static cv::Mat rgbFloat(const fs::path& path) {
    cv::Mat bgr=cv::imread(path.string()), rgb;
    if(bgr.empty())throw std::runtime_error("Missing image: "+path.string());
    cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB); rgb.convertTo(rgb,CV_32FC3,1.0/255.0); return rgb;
}
int main(int argc,char**argv) {
 try {
    if(argc!=5)throw std::runtime_error("Usage: decxin_diskchungs DATASET FINAL_ORB_RUN GAUSSIAN_YAML NEW_OUTPUT");
    fs::path dataset=fs::absolute(argv[1]), native=fs::absolute(argv[2]);
    fs::path config=fs::absolute(argv[3]), output=fs::absolute(argv[4]);
    cv::FileStorage offline_config(config.string(),cv::FileStorage::READ);
    int train_iterations=offline_config["Offline.iterations_per_keyframe"].empty()?8:int(offline_config["Offline.iterations_per_keyframe"]);
    if(train_iterations<1||train_iterations>1000)throw std::runtime_error("Invalid offline training iteration budget");
    offline_config.release();
    if(fs::exists(output))throw std::runtime_error("Output directory must be new");
    if(!torch::cuda::is_available())throw std::runtime_error("CUDA unavailable");
    auto maps=readJson(native/"NativeMaps.json");auto status=readJson(native/"RunStatus.json");
    if(maps["maps"].size()!=1 || !maps["maps"][0]["imu_initialized"].asBool() || !status["stereo_inertial"].asBool())
       throw std::runtime_error("Require one completed IMU-initialized native map");
    std::string stem="map_"+maps["maps"][0]["map_id"].asString()+"_"+maps["maps"][0]["init_kf_id"].asString();
    std::ifstream trajectories(native/(stem+"_KeyFrameTrajectory.txt")), images(dataset/"stereo.csv");
    if(!trajectories||!images)throw std::runtime_error("Missing trajectory or stereo index");
    std::map<int64_t,Exposure> exposures;std::string line;std::getline(images,line);
    while(std::getline(images,line)) {
       std::istringstream row(line);std::string t,l,r;std::getline(row,t,',');std::getline(row,l,',');std::getline(row,r,',');
       exposures.emplace(std::stoll(t),Exposure{dataset/l,dataset/r});
    }
    struct Pose {int64_t ns;Sophus::SE3f Twc;Exposure exposure;}; std::vector<Pose> poses;
    while(std::getline(trajectories,line)) {
       std::istringstream row(line);std::string stamp;float x,y,z,qx,qy,qz,qw;
       if(!(row>>stamp>>x>>y>>z>>qx>>qy>>qz>>qw))throw std::runtime_error("Malformed native pose");
       int64_t ns=std::llround(std::stold(stamp)*1000000000.L);
       auto it=exposures.lower_bound(ns);
       if(it==exposures.end())--it;
       if(it!=exposures.begin()) {auto prev=std::prev(it);if(std::abs(prev->first-ns)<std::abs(it->first-ns))it=prev;}
       if(std::abs(it->first-ns)>2000)throw std::runtime_error("No exact stereo exposure for keyframe");
       Eigen::Quaternionf q(qw,qx,qy,qz);Eigen::Vector3f p(x,y,z);
       if(!p.allFinite()||!q.coeffs().allFinite()||std::abs(q.norm()-1.f)>0.01f)throw std::runtime_error("Invalid native pose");
       poses.push_back({it->first,Sophus::SE3f(q.normalized(),p),it->second});
    }
    if(poses.empty()||poses.size()!=maps["maps"][0]["keyframes"].asUInt())throw std::runtime_error("Incomplete native keyframes");
    fs::create_directories(output); fs::current_path(output);
    for(const auto& file:{"NativeMaps.json","RunStatus.json","InputManifest.json"})fs::copy_file(native/file,output/(std::string("ORB_")+file));
    fs::copy_file(config,output/"GaussianConfig.yaml");
    fs::copy_file(native/(stem+"_KeyFrameTrajectory.txt"),output/"InputKeyFrameTrajectory.txt");
    // Null SLAM means finalized external poses. This avoids the upstream live
    // VIO scale-refinement handler, which is explicitly unimplemented.
    auto mapper=std::make_shared<OfflineMapper>(nullptr,config,output,0,torch::kCUDA,
                         ORB_SLAM3::System::STEREO,(dataset/"orbslam3.yaml").string());
    mapper->scene_->cameras_extent_=1.f;
    mapper->training_start_time_=std::chrono::steady_clock::now();
    std::ofstream ledger(output/"ProcessedKeyframes.csv");ledger<<"stamp_ns,selected,iteration\n";
    for(size_t i=0;i<poses.size();++i) {
       const auto& frame=poses[i];auto left=rgbFloat(frame.exposure.left),right=rgbFloat(frame.exposure.right);
       size_t before=mapper->scene_->keyframes().size();
       mapper->handleNewKeyframeFromExternal(left,right,frame.Twc.inverse(),frame.ns*1e-9);
       if(mapper->scene_->keyframes().size()>before)
           mapper->scene_->keyframes().at(before)->img_filename_=std::to_string(frame.ns);
       if(!mapper->initial_mapped_) {
          mapper->gaussians_->trainingSetup(mapper->opt_params_);mapper->initial_mapped_=true;
       }
       for(int iteration=0;iteration<train_iterations;++iteration)mapper->trainForOneIteration();
       if(i==0 || (i+1)%100==0 || i+1==poses.size()) {
           auto preview=mapper->renderFromPose(frame.Twc.inverse(),left.cols,left.rows);
           cv::Mat bgr, rendered;
           cv::cvtColor(std::get<0>(preview),bgr,cv::COLOR_RGB2BGR);
           bgr.convertTo(rendered,CV_8UC3,255.0);
           fs::create_directories(output/"previews");
           cv::imwrite((output/"previews"/(std::to_string(i)+"_render.png")).string(),rendered);
           cv::cvtColor(left,bgr,cv::COLOR_RGB2BGR);bgr.convertTo(rendered,CV_8UC3,255.0);
           cv::imwrite((output/"previews"/(std::to_string(i)+"_input.png")).string(),rendered);
       }
       // Keep image/depth/feature caches bounded as well as Gaussian chunks.
       for(auto& item:mapper->scene_->keyframes())if(item.second->loaded_)item.second->saveDataToDisk();
       ledger<<frame.ns<<','<<(mapper->scene_->keyframes().size()>before)<<','<<mapper->getIteration()<<'\n';ledger.flush();
       if((i+1)%10==0)std::cout<<"Mapped final keyframes "<<i+1<<'/'<<poses.size()<<std::endl;
    }
    mapper->saveTotalGaussians("_shutdown");
    if(!mapper->saveScene(output/(std::to_string(mapper->getIteration())+"_shutdown")/"data"))throw std::runtime_error("Scene save failed");
    mapper->writeTrainingMetricsCSV(output);
    std::ofstream report(output/"RunStatus.json");
    report<<"{\"mapper\":\"DiskChunGS\",\"pose_source\":\"final_ORB_SLAM3_stereo_imu_keyframes\",\"frame\":\"native_ORB_map\",\"input_keyframes\":"<<poses.size()
          <<",\"mapped_keyframes\":"<<mapper->scene_->keyframes().size()<<",\"iterations_per_keyframe\":"<<train_iterations<<",\"gaussian_iterations\":"<<mapper->getIteration()<<"}\n";
    std::cout<<"Final native-frame DiskChunGS scene saved to "<<output<<std::endl;
    return 0;
 }catch(const std::exception& e){std::cerr<<"DECXIN DiskChunGS: "<<e.what()<<std::endl;return 1;}
}

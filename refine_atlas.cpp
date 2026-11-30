// Batch stereo BA on a COPY of a finished reference. The first keyframe stays
// fixed; calibrated stereo fixes scale. No descriptor or vocabulary changes.
#include "export_native_maps.hpp"
#include "ORB-SLAM3/include/Optimizer.h"
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs=std::filesystem;
struct Error {size_t observations=0;double squared=0;double rms()const{return observations?std::sqrt(squared/observations):0.;}};
Error reprojection(ORB_SLAM3::Map* map) {
    Error e;
    for(auto* k:map->GetAllKeyFrames())if(k&&!k->isBad()) {
        const auto points=k->GetMapPointMatches();const auto Tcw=k->GetPose();
        for(size_t i=0;i<points.size()&&i<k->mvKeysUn.size();++i) {
            auto* p=points[i];if(!p||p->isBad())continue;
            auto pc=Tcw*p->GetWorldPos();if(pc.z()<=0)continue;
            double u=k->fx*pc.x()/pc.z()+k->cx,v=k->fy*pc.y()/pc.z()+k->cy;
            e.squared+=std::pow(u-k->mvKeysUn[i].pt.x,2)+std::pow(v-k->mvKeysUn[i].pt.y,2);e.observations+=2;
            if(i<k->mvuRight.size()&&k->mvuRight[i]>=0) {
                e.squared+=std::pow(u-k->mbf/pc.z()-k->mvuRight[i],2);++e.observations;
            }
        }
    }
    return e;
}
int main(int argc,char** argv){try {
    if(argc!=5)throw std::runtime_error("refine_atlas VOCABULARY EXPORTED_DATASET NATIVE_RUN NEW_OUTPUT");
    auto vocab=fs::absolute(argv[1]),data=fs::absolute(argv[2]),input=fs::absolute(argv[3]),out=fs::absolute(argv[4]);
    if(fs::exists(out))throw std::runtime_error("Refinement output must be new");
    fs::create_directories(out);fs::current_path(out);
    std::ifstream source(data/"orbslam3.yaml");std::ofstream settings(out/"settings.yaml");std::string line;
    while(std::getline(source,line))if(line.rfind("System.LoadAtlasFromFile",0)!=0)settings<<line<<'\n';
    settings<<"System.LoadAtlasFromFile: "<<std::quoted(fs::relative(input/"Map",out).string())<<'\n';settings.close();
    auto slam=std::make_shared<ORB_SLAM3::System>(vocab.string(),(out/"settings.yaml").string(),ORB_SLAM3::System::IMU_STEREO,false);
    slam->Shutdown();
    auto* atlas=slam->getAtlas();auto maps=atlas->GetAllMaps();ORB_SLAM3::Map* selected=nullptr;
    for(auto* m:maps)if(m&&m->KeyFramesInMap()) {
        if(selected)throw std::runtime_error("Require one nonempty reference map");selected=m;
    }
    if(!selected)throw std::runtime_error("No loaded keyframes");
    atlas->ChangeMap(selected);for(auto* m:maps)if(m!=selected)atlas->SetMapBad(m);atlas->RemoveBadMaps();
    auto frames=selected->GetAllKeyFrames();ORB_SLAM3::KeyFrame* origin=nullptr;
    for(auto* k:frames)if(k->mnId==selected->GetInitKFid())origin=k;
    if(!origin)throw std::runtime_error("Missing fixed reference keyframe");
    const auto fixed=origin->GetPose().matrix();const auto before=reprojection(selected);
    std::cout<<"Stereo BA before: "<<before.rms()<<" px, "<<before.observations<<" observations\n"<<std::flush;
    ORB_SLAM3::Optimizer::GlobalBundleAdjustemnt(selected,20,nullptr,0,true);
    const auto after=reprojection(selected);
    if((origin->GetPose().matrix()-fixed).norm()>1e-6)throw std::runtime_error("Fixed reference pose moved");
    std::cout<<"Stereo BA after: "<<after.rms()<<" px\n"<<std::flush;
    exportNativeMaps(slam,out);
    for(const auto& name:{"InputManifest.json","TrackingHealth.csv"})fs::copy_file(input/name,out/name);
    std::ofstream status(out/"RunStatus.json");status<<"{\"stereo_inertial\":true,\"gaussian_trained\":false,\"pose_refinement\":\"native calibrated stereo global BA\"}\n";
    std::ofstream report(out/"Refinement.json");report<<"{\"iterations\":20,\"world_scale\":1,\"fixed_keyframe\":"<<origin->mnId
        <<",\"before_rms_px\":"<<before.rms()<<",\"after_rms_px\":"<<after.rms()<<",\"observations\":"<<after.observations
        <<",\"note\":\"Visual stereo batch refinement of a completed SI map; reference is read-only during deployment\"}\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

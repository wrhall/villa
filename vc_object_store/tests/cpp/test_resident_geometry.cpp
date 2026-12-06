#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include <vc_object_store/geometry/VertexIndex.hpp>
#include <random>
#include <stdexcept>
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while(false)
int main() {
    std::mt19937 rng(17);
    cv::Mat_<cv::Vec3f> points(17,19);
    std::vector<uint8_t> valid(points.total(),1);
    for (std::size_t i=0;i<points.total();++i) {
        points(int(i))={float(int(rng()%30)-15),float(int(rng()%30)-15),float(int(rng()%30)-15)};
        valid[i]=rng()%4!=0;
    }
    vc::geometry::VertexIndex index;index.rebuild(points,valid);
    for(int trial=0;trial<200;++trial) {
        const cv::Vec3f query{float(int(rng()%40)-20),float(int(rng()%40)-20),float(int(rng()%40)-20)};
        float best=INFINITY;std::size_t chosen=0;
        for(std::size_t i=0;i<points.total();++i) if(valid[i]) {
            const auto d=points(int(i))-query;const float squared=d.dot(d);
            if(squared<best) {best=squared;chosen=i;}
        }
        const auto hit=index.nearest(query);CHECK(hit && hit->index==chosen && hit->distanceSq==best);
    }
    // Large finite coordinates must not overflow float distance comparisons.
    cv::Mat_<cv::Vec3f> huge(1,2);
    huge(0,0)={2e20f,0,1}; huge(0,1)={1e20f,0,1};
    index.rebuild(huge);
    CHECK(index.nearest({0,0,1})->index==1);
    cv::Mat_<cv::Vec3f> grid(2,2);
    grid(0,0)={0,0,0};grid(0,1)={1,0,0};grid(1,0)={0,1,0};grid(1,1)={1,1,2};
    valid.assign(4,1);
    auto a=std::make_shared<vc::object_links::SurfaceGrid>(grid,cv::Vec2f(1,1),valid);
    auto b=std::make_shared<vc::object_links::SurfaceGrid>(grid,cv::Vec2f(1,1),valid);
    vc::object_links::SurfaceIndex surfaces;surfaces.rebuild({a,b});
    vc::object_links::SurfaceIndex::PointQuery query{{0.5f,0.5f,0},0,{}};
    CHECK(surfaces.locateAll(query).size()==2);
    CHECK(surfaces.locate(query)->grid==cv::Vec2f(0.5f,0.5f));
    std::unordered_set<vc::object_links::SurfaceGrid*> excluded{a.get()};
    query.surfaces.excludeRaw=&excluded;
    CHECK(surfaces.locate(query)->surface==b);
    query.surfaces.only=a.get();CHECK(!surfaces.locate(query));
    // Verify BoundsIndex::nearest()-backed locate() matches locateAll() + min_element across multi-tile meshes.
    cv::Mat_<cv::Vec3f> sheet1(20,20), sheet2(20,20);
    for(int r=0;r<20;++r) for(int c=0;c<20;++c) {
        sheet1(r,c)={float(c),float(r),0.2f*std::sin(0.3f*c)};
        sheet2(r,c)={float(c),float(r),3.5f+0.2f*std::cos(0.3f*r)};
    }
    auto s1=std::make_shared<vc::object_links::SurfaceGrid>(sheet1,cv::Vec2f(1,1));
    auto s2=std::make_shared<vc::object_links::SurfaceGrid>(sheet2,cv::Vec2f(1,1));
    surfaces.rebuild({s1,s2});
    for(int trial=0;trial<100;++trial) {
        const cv::Vec3f pt{float(rng()%22)-1.f,float(rng()%22)-1.f,float(int(rng()%10)-2)*0.7f};
        for(float tol : {1.0f, 5.0f, 25.0f}) {
            const vc::object_links::SurfaceIndex::PointQuery q{pt,tol,{}};
            const auto fast=surfaces.locate(q);
            const auto all=surfaces.locateAll(q);
            CHECK(fast.has_value()==!all.empty());
            if(fast) {
                const auto ref=*std::min_element(all.begin(),all.end(),[](const auto& x,const auto& y){return x.distance<y.distance;});
                CHECK(fast->surface==ref.surface && fast->cell==ref.cell && fast->distance==ref.distance);
            }
        }
    }
    // Equal-distance tie across distinct horizontal tiles must follow sorted tile index order
    // (tile (row=0,col=0) cell (0,1) beats tile (row=0,col=8) cell (8,0)), matching locateAll().
    {
        cv::Mat_<cv::Vec3f> tiePts(3,10);
        std::vector<uint8_t> tieValid(30,0);
        for (auto [row,col] : {std::pair{1,0}, std::pair{0,8}}) {
            for (int y=0;y<2;++y) for (int x=0;x<2;++x) {
                tiePts(row+y,col+x)={float(x),float(y),0.f};
                tieValid[(row+y)*10+col+x]=1;
            }
        }
        surfaces.rebuild({std::make_shared<vc::object_links::SurfaceGrid>(tiePts,cv::Vec2f(1,1),tieValid)});
        const vc::object_links::SurfaceIndex::PointQuery tq{{0.25f,0.25f,0.f},0.01f,{}};
        const auto all=surfaces.locateAll(tq);
        const auto pick=surfaces.locate(tq);
        CHECK(all.size()==1 && pick.has_value());
        CHECK(pick->cell==all.front().cell && pick->cell==cv::Vec2i(0,1));
    }
    // Across-surface tie where distinct squared distances round to the same float sqrt(distSq):
    // locate() must prefer the smaller surface id, matching locateAll() + std::min_element().
    {
        cv::Mat_<cv::Vec3f> g0(2,2), g1(2,2);
        const std::vector<uint8_t> allValid(4, 1);
        // Query at (0, 0, 1): g1 vertex (0,0,0) has distSq=1.0f; g0 shifted by epsX so
        // distSq = 1.0f + epsX^2 = nextafter(1.0f, 2.0f) > 1.0f yet float sqrt(distSq) == 1.0f.
        const float epsX = std::sqrt(std::nextafter(1.f, 2.f) - 1.f);
        CHECK(1.f + epsX * epsX > 1.f && std::sqrt(1.f + epsX * epsX) == 1.f);
        g0(0,0)={epsX,0,0}; g0(0,1)={epsX+1.f,0,0}; g0(1,0)={epsX,1.f,0}; g0(1,1)={epsX+1.f,1.f,0};
        g1(0,0)={0,0,0};    g1(0,1)={1.f,0,0};      g1(1,0)={0,1.f,0};    g1(1,1)={1.f,1.f,0};
        auto sg0=std::make_shared<vc::object_links::SurfaceGrid>(g0,cv::Vec2f(1,1),allValid);
        auto sg1=std::make_shared<vc::object_links::SurfaceGrid>(g1,cv::Vec2f(1,1),allValid);
        const vc::object_links::SurfaceIndex::PointQuery aq{{0.f,0.f,1.f},2.f,{}};
        // Test both surface orderings: {sg0, sg1} (slightly larger distSq on surface 0) and {sg1, sg0}.
        for (const auto& order : {std::vector<vc::object_links::SurfaceIndex::SurfacePtr>{sg0, sg1},
                                  std::vector<vc::object_links::SurfaceIndex::SurfacePtr>{sg1, sg0}}) {
            surfaces.rebuild(order);
            const auto all=surfaces.locateAll(aq);
            const auto pick=surfaces.locate(aq);
            CHECK(all.size()==2 && pick.has_value());
            CHECK(all[0].distance == all[1].distance);
            const auto ref=*std::min_element(all.begin(),all.end(),[](const auto& x,const auto& y){return x.distance<y.distance;});
            CHECK(pick->surface==ref.surface && pick->surface==order[0] && pick->distance==ref.distance && pick->cell==ref.cell);
        }
    }
}

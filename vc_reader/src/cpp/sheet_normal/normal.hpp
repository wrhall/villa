#pragma once
#include "../symmetric_eigen.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef __CUDACC__
#define VCR_SHEET_HD __host__ __device__
#else
#define VCR_SHEET_HD
#endif
#ifdef VC_READER_CUDA
#include "../cuda_buffer.hpp"
#endif
namespace vcr::sheet_normal {
#ifdef VC_READER_CUDA
// image/output are device storage; centers are host XYZ/validity metadata.
device::Storage cuda(const void* image, bool floating, const float* centers,
                     std::size_t batch, int device, device::Storage output = {});
#endif
inline constexpr const char* recipe="ct-anisotropic-1-24-4-grid3-r48-v4";
constexpr int width=109, sites=33, count=sites*sites*sites;
constexpr int zcount=sites*width*width, ycount=sites*sites*width;
// Where the patch of one XYZ query sits: its ZYX start, and the query's XYZ offset from the
// 3-voxel lattice. Global coordinates stay float64 until the lattice origin is removed.
// valid: the whole patch lies inside the volume (shape ZYX).
inline void region(const double* xyz,const std::int64_t* shape,std::int64_t* start,float* offset,bool* valid) {
    *valid=true;
    for(int axis=0;axis<3;++axis) {
        if(!std::isfinite(xyz[axis]) || std::abs(xyz[axis])>=0x1p52) throw std::invalid_argument("invalid sheet-normal point");
        const double lattice=std::floor(xyz[axis]/3)*3;
        start[2-axis]=std::int64_t(lattice)-54;
        // float32 can round a difference just below 3 up to 3: keep the open bound.
        offset[axis]=std::min(float(xyz[axis]-lattice),std::nextafter(3.f,0.f));
        *valid&=start[2-axis]>=0 && start[2-axis]+width<=shape[2-axis];
    }
}
// The patch-local XYZ center and validity the estimators take, for offsets in [0,3).
inline void center(const float* offset,bool valid,float* out) {
    for(int axis=0;axis<3;++axis) {
        if(!std::isfinite(offset[axis]) || offset[axis]<0 || offset[axis]>=3) throw std::invalid_argument("offsets_xyz must be finite (B,3) values in [0,3)");
        // Preserve the open upper bound after float32 addition near a lattice edge.
        out[axis]=std::min(offset[axis]+48.f,std::nextafter(51.f,48.f));
    }
    out[3]=valid;
}
// Centers (B,4) are patch-local XYZ in [48,51) plus validity.
inline void check_centers(const float* centers,std::size_t batch) {
    for(std::size_t b=0;b<batch;++b) for(int j=0;j<3;++j)
        if(!std::isfinite(centers[4*b+j]) || centers[4*b+j]<48 || centers[4*b+j]>=51)
            throw std::invalid_argument("center must be in [48,51)");
}
struct Kernels {
    float taps[4][13]{}; // smooth/derivative sigma 2, then sigma 1, zero padded
    Kernels() {
        for(int scale=0;scale<2;++scale) {
            double sigma=scale ? 1. : 2., sum=0;
            int r=scale ? 3 : 6;
            for(int j=-r;j<=r;++j) sum+=std::exp(-.5*j*j/(sigma*sigma));
            for(int j=-r;j<=r;++j) {
                double g=std::exp(-.5*j*j/(sigma*sigma))/sum;
                taps[scale*2][j+6]=float(g);
                taps[scale*2+1][j+6]=float(g*j/(sigma*sigma));
            }
        }
    }
};
inline const Kernels& shared_kernels() {
    static const Kernels k;
    return k;
}
// Only the seven tensor sums and the 3x3 eigensystem use float64: the
// relative eigengap validity threshold is 1e-6, including low-contrast CT.
// Images, separable filters, gradients and magnitudes are float32.
VCR_SHEET_HD inline bool principal(const double* sums, double* normal, double& gap) {
    if(!(sums[6]>0)) return false;
    double a[9]={sums[0],sums[1],sums[2],sums[1],sums[3],sums[4],sums[2],sums[4],sums[5]};
    for(double& v:a) v/=sums[6];
    double values[3], vectors[9];
    math::symmetric_eigen(a,3,values,vectors);
    if(!(values[2]>1e-12)) return false;
    gap=(values[2]-values[1])/values[2];
    if(!(gap>1e-6)) return false;
    for(int j=0;j<3;++j) normal[j]=vectors[3*j+2];
    return true;
}
VCR_SHEET_HD inline float magnitude(float x,float y,float z) {
    return float(sqrt(double(x)*x+double(y)*y+double(z)*z));
}
VCR_SHEET_HD inline void contribution(int i,const float* g,const float* center,
                                    const double* normal,float floor,bool refine,double* sums) {
    double x=3*(i%sites)-center[0], y=3*((i/sites)%sites)-center[1], z=3*(i/(sites*sites))-center[2];
    double exponent=(x*x+y*y+z*z)/576.;
    if(refine) { double along=x*normal[0]+y*normal[1]+z*normal[2]; exponent+=along*along*(1./16.-1./576.); }
    double gx=g[i], gy=g[count+i], gz=g[2*count+i];
    double weight=exp(-.5*exponent);
    if(refine) { float mag=magnitude(float(gx),float(gy),float(gz)); weight/=mag>floor ? mag : floor; }
    sums[0]+=weight*gx*gx; sums[1]+=weight*gx*gy; sums[2]+=weight*gx*gz;
    sums[3]+=weight*gy*gy; sums[4]+=weight*gy*gz; sums[5]+=weight*gz*gz; sums[6]+=weight;
}
// Filtered gradients depend only on the patch, not the query center. Keep
// them immutable while evaluating nearby centers (e.g. integration stages).
struct CpuPatch {
    std::unique_ptr<float[]> gradients=std::make_unique_for_overwrite<float[]>(6*count);
    std::unique_ptr<double[]> refine_inv_mag=std::make_unique_for_overwrite<double[]>(count);
    float floor=0;
    void evaluate(const float* center,float* output) const {
        std::fill_n(output,4,0.f);
        if(!center[3]) return;
        const double cx=center[0], cy=center[1], cz=center[2];
        // Pass 0 Gaussian weight is separable: exp(-0.5*(x^2+y^2+z^2)/576) = wx[ix]*wy[iy]*wz[iz].
        double wx[sites], wy[sites], wz[sites];
        constexpr double kIso = -0.5 / 576.;
        for(int i=0;i<sites;++i) {
            const double dx=3*i-cx, dy=3*i-cy, dz=3*i-cz;
            wx[i]=std::exp(kIso*dx*dx);
            wy[i]=std::exp(kIso*dy*dy);
            wz[i]=std::exp(kIso*dz*dz);
        }
        double normal[3]{},gap=0;
        {
            const float* g0=gradients.get();
            const float* g1=g0+count;
            const float* g2=g1+count;
            double sums[7]{};
            for(int iz=0;iz<sites;++iz) {
                const double wz_v=wz[iz];
                for(int iy=0;iy<sites;++iy) {
                    const double wzy=wz_v*wy[iy];
                    const int base=(iz*sites+iy)*sites;
                    for(int ix=0;ix<sites;++ix) {
                        const int i=base+ix;
                        const double w=wzy*wx[ix];
                        const double gx=g0[i], gy=g1[i], gz=g2[i];
                        sums[0]+=w*gx*gx; sums[1]+=w*gx*gy; sums[2]+=w*gx*gz;
                        sums[3]+=w*gy*gy; sums[4]+=w*gy*gz; sums[5]+=w*gz*gz; sums[6]+=w;
                    }
                }
            }
            if(!principal(sums,normal,gap)) return;
        }
        // Refine passes 1..3: multiply separable isotropic weight by 1D normal-slab Gaussian
        // exp(-kAniso * along^2) using exact multiplicative recurrence along x, pruning
        // sites with |along| > kAlongLimit where exp(-kAniso*along^2) < 2.7e-18 (< 0.02 ULP).
        constexpr double kAniso = 0.5 * (1. / 16. - 1. / 576.);
        constexpr double kAlongLimit = 36.5;
        const float* g0=gradients.get()+3*count;
        const float* g1=g0+count;
        const float* g2=g1+count;
        const double* inv_mag=refine_inv_mag.get();
        for(int pass=1;pass<4;++pass) {
            const double nx=normal[0], ny=normal[1], nz=normal[2];
            const double step_x=3.*nx;
            const double rho=std::exp(-2.*kAniso*step_x*step_x);
            const bool nx_tiny=std::abs(step_x)<1e-12;
            const double inv_step_x=nx_tiny ? 0. : 1./step_x;
            double sums[7]{};
            for(int iz=0;iz<sites;++iz) {
                const double wz_v=wz[iz];
                const double along_z=(3*iz-cz)*nz;
                for(int iy=0;iy<sites;++iy) {
                    const double a0=along_z+(3*iy-cy)*ny-cx*nx;
                    int ix_lo=0, ix_hi=sites-1;
                    if(nx_tiny) {
                        if(std::abs(a0)>kAlongLimit) continue;
                    } else {
                        const double t0=(-kAlongLimit-a0)*inv_step_x;
                        const double t1=(kAlongLimit-a0)*inv_step_x;
                        const double lo=t0<t1 ? t0 : t1;
                        const double hi=t0<t1 ? t1 : t0;
                        if(hi<0. || lo>double(sites-1)) continue;
                        if(lo>0.) ix_lo=int(std::ceil(lo));
                        if(hi<double(sites-1)) ix_hi=int(std::floor(hi));
                        if(ix_lo>ix_hi) continue;
                    }
                    const double wzy=wz_v*wy[iy];
                    const int base=(iz*sites+iy)*sites;
                    const double a_start=a0+ix_lo*step_x;
                    double f=std::exp(-kAniso*a_start*a_start);
                    double r=std::exp(-kAniso*(2.*a_start*step_x+step_x*step_x));
                    for(int ix=ix_lo;ix<=ix_hi;++ix) {
                        const int i=base+ix;
                        const double w=wzy*wx[ix]*f*inv_mag[i];
                        const double gx=g0[i], gy=g1[i], gz=g2[i];
                        sums[0]+=w*gx*gx; sums[1]+=w*gx*gy; sums[2]+=w*gx*gz;
                        sums[3]+=w*gy*gy; sums[4]+=w*gy*gz; sums[5]+=w*gz*gz; sums[6]+=w;
                        f*=r;
                        r*=rho;
                    }
                }
            }
            if(!principal(sums,normal,gap)) return;
        }
        for(int j=0;j<3;++j) output[j]=float(normal[j]);
        output[3]=float(gap);
    }
};

struct CpuWorkspace {
    const Kernels& k=shared_kernels();
    // Each zz slice is independent: keeping 1-slice z (190 KiB) and y (86 KiB) cuts
    // workspace RAM 17x (9.27 MiB -> 0.55 MiB) and keeps z/y hot in L2 cache.
    static constexpr int plane_size=width*width;
    static constexpr int slice_y_size=sites*width;
    std::unique_ptr<float[]> z_slice=std::make_unique_for_overwrite<float[]>(4*plane_size);
    std::unique_ptr<float[]> y_slice=std::make_unique_for_overwrite<float[]>(6*slice_y_size);
    std::vector<float> mags=std::vector<float>(count);
    std::vector<float> raw_mags=std::vector<float>(count);
    template<class T> void prepare(const T* src,CpuPatch& patch) {
        float* g=patch.gradients.get();
        constexpr float inv255=1.f/255.f;
        for(int zz=0;zz<sites;++zz) {
            for(int c=0;c<4;++c) {
                const int j0=(c>=2) ? 3 : 0;
                const int j1=(c>=2) ? 10 : 13;
                float* dst=z_slice.get()+c*plane_size;
                std::fill_n(dst,plane_size,0.f);
                for(int j=j0;j<j1;++j) {
                    const float w=k.taps[c][j];
                    if(w==0.f) continue;
                    const T* plane=src+(3*zz+j)*plane_size;
                    for(int i=0;i<plane_size;++i) dst[i]+=w*(float(plane[i])*inv255);
                }
            }
            // Y-pass on L2-hot z_slice -> L1/L2-hot y_slice.
            for(int c=0;c<6;++c) {
                const int scale=c/3, axis=c%3, zc=2*scale+(axis==2), yc=2*scale+(axis==1);
                const int j0=scale ? 3 : 0;
                const int j1=scale ? 10 : 13;
                const float* z_ch=z_slice.get()+zc*plane_size;
                float* y_ch=y_slice.get()+c*slice_y_size;
                for(int yy=0;yy<sites;++yy) {
                    float* dst=y_ch+yy*width;
                    std::fill_n(dst,width,0.f);
                    for(int j=j0;j<j1;++j) {
                        const float w=k.taps[yc][j];
                        if(w==0.f) continue;
                        const float* row=z_ch+(3*yy+j)*width;
                        for(int xx=0;xx<width;++xx) dst[xx]+=w*row[xx];
                    }
                }
            }
            // X-pass on L1/L2-hot y_slice -> patch.gradients slice zz.
            for(int c=0;c<6;++c) {
                const int scale=c/3, xc=2*scale+(c%3==0);
                const int j0=scale ? 3 : 0;
                const int j1=scale ? 10 : 13;
                const float* y_ch=y_slice.get()+c*slice_y_size;
                float* g_slice=g+c*count+zz*(sites*sites);
                for(int yy=0;yy<sites;++yy) {
                    const float* y_row=y_ch+yy*width;
                    float* g_row=g_slice+yy*sites;
                    for(int x=0;x<sites;++x) {
                        float value=0.f;
                        const float* src_x=y_row+3*x;
                        for(int j=j0;j<j1;++j) value+=k.taps[xc][j]*src_x[j];
                        g_row[x]=value;
                    }
                }
            }
        }
        for(int i=0;i<count;++i) {
            const float m=magnitude(g[3*count+i],g[4*count+i],g[5*count+i]);
            raw_mags[i]=m;
            mags[i]=m;
        }
        std::nth_element(mags.begin(),mags.begin()+count/2,mags.end());
        patch.floor=std::max(mags[count/2],1e-8f);
        const float fl=patch.floor;
        double* inv_mag=patch.refine_inv_mag.get();
        for(int i=0;i<count;++i) inv_mag[i]=1./double(raw_mags[i]>fl ? raw_mags[i] : fl);
    }
};

template<class T> inline void cpu(const T* image,const float* centers,float* output,std::size_t batch) {
    check_centers(centers,batch);
    CpuWorkspace workspace;
    CpuPatch patch;
    for(std::size_t b=0;b<batch;++b) {
        std::fill_n(output+b*4,4,0.f);
        if(!centers[4*b+3]) continue;
        workspace.prepare(image+b*width*width*width,patch);
        patch.evaluate(centers+b*4,output+b*4);
    }
}
}
#undef VCR_SHEET_HD

/* Silverlay local pixel kernels. See ../LICENSE.txt.
 *
 * No allocations, OpenMP or persistent state. Calls process disjoint rows of
 * contiguous float32 images. The Python bindings validate array layout before
 * dispatch and keep all storage alive until every stripe has joined.
 */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#define INTERVALS 65536
API uint32_t silverlay_pixels_abi(void) { return 0x070002u; }
static inline float minf(float a, float b) { return a < b ? a : b; }
static inline float maxf(float a, float b) { return a > b ? a : b; }
static inline float unit(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }
static inline float luma(float r, float g, float b) {
    return r * .2126f + g * .7152f + b * .0722f;
}
static inline float lookup(const float *table, float x) {
    if (!(x >= 0.f)) return x; /* Includes NaN, never convert it to an index. */
    if (x >= 1.f) return table[INTERVALS];
    float u = x * INTERVALS;
    int ix = (int)u;
    return table[ix] + (table[ix+1]-table[ix]) * (u-ix);
}
static inline float encoded(float x, const float *table) {
    if (x <= 0.0031308f) return x * 12.92f;
    if (x <= 1.f) return lookup(table,x);
    return powf(x,1.f/2.4f)*1.055f-.055f;
}
static inline float curve(float x, const float *points, int count) {
    if (x <= points[0]) return points[1];
    if (x >= points[2*count-2]) return points[2*count-1];
    for (int i=2; i<2*count; i+=2) {
        if (x<=points[i]) {
            float den=points[i]-points[i-2];
            float k=den>0.f ? (x-points[i-2])/den : 1.f;
            return points[i-1]+(points[i+1]-points[i-1])*k;
        }
    }
    return x;
}
/* Exposure and WB gains are applied in linear light. Tone, curve and chroma
 * ordering exactly follow engine._render_color and engine._tone_strip. */
API void sl_color(size_t first, size_t end, const float *src, float *dst,
                  const float *p,const float *table,const float *points,int nc) {
    const int tone=p[4]!=0 || p[5]!=0 || p[6]!=0 || p[7]!=0;
    const float span=p[11], knee=1.f-span;
    for (size_t k=first; k<end; ++k) {
        size_t i=k*3;
        float r=src[i]*p[0]*p[1], g=src[i+1]*p[0]*p[2], b=src[i+2]*p[0]*p[3];
        if (span>0) {
            const float peak=maxf(r,maxf(g,b));
            if (peak>knee) {
                const float d=peak-knee;
                const float gain=minf(1.f,(knee+d/(1.f+d/span))/peak);
                const float s=1.f+(gain-1.f)*p[12];
                r*=s; g*=s; b*=s;
            }
        }
        r=encoded(r,table); g=encoded(g,table); b=encoded(b,table);
        if (tone) {
            const float y=unit(luma(r,g,b)), z=1.f-y;
            const float y2=y*y, z2=z*z;
            const float d=p[4]*(y2*y)+p[5]*sqrtf(y)*z2+p[6]*(y2*y2*y)+p[7]*(z2*z2*z);
            r+=d; g+=d; b+=d;
        }
        if (p[8]!=1.f) {
            r=(r-.5f)*p[8]+.5f; g=(g-.5f)*p[8]+.5f; b=(b-.5f)*p[8]+.5f;
        }
        r=unit(r); g=unit(g); b=unit(b);
        if (nc) { r=curve(r,points,nc); g=curve(g,points,nc); b=curve(b,points,nc); }
        if (p[9]!=1.f || p[10]!=0.f) {
            const float y=luma(r,g,b);
            const float z=1.f-(maxf(r,maxf(g,b))-minf(r,minf(g,b)));
            const float s=p[9]*(1.f+p[10]*(z*z));
            r=unit((r-y)*s+y); g=unit((g-y)*s+y); b=unit((b-y)*s+y);
        }
        dst[i]=r; dst[i+1]=g; dst[i+2]=b;
    }
}
/* Each table maps display -> linear -> gain -> display for one channel,
 * followed by the optional contrast curve, independent of the subject matte. */
API void sl_background(size_t first,size_t end,const float *src,float *dst,
                       const float *mask,const float *tables,const float *matrix) {
    const float *t0=tables,*t1=tables+(INTERVALS+1),*t2=tables+2*(INTERVALS+1);
    for (size_t k=first;k<end;++k) {
        size_t i=k*3;
        const float a=1.f-mask[k];
        const float r=src[i], g=src[i+1], b=src[i+2];
        if (a==0.f) { dst[i]=r; dst[i+1]=g; dst[i+2]=b; continue; }
        const float x=lookup(t0,unit(r)), y=lookup(t1,unit(g)), z=lookup(t2,unit(b));
        dst[i]=r+(unit(x*matrix[0]+y*matrix[1]+z*matrix[2])-r)*a;
        dst[i+1]=g+(unit(x*matrix[3]+y*matrix[4]+z*matrix[5])-g)*a;
        dst[i+2]=b+(unit(x*matrix[6]+y*matrix[7]+z*matrix[8])-b)*a;
    }
}
/* Only this final arithmetic pass is native. Gaussian blur and gradients keep
 * OpenCV's border policy, kernel and tile overlap for identical edge support. */
API void sl_sharpen(size_t first,size_t end,const float *in,const float *blur,
                    const float *grad,float *out, float amount,float mask) {
    for (size_t k=first;k<end;++k) {
        const size_t i=k*3;
        const float r=in[i]-blur[i], g=in[i+1]-blur[i+1], b=in[i+2]-blur[i+2];
        float f=unit((grad[k]-(.001f+.012f*mask))/(.012f+.02f*mask));
        f=f*f*(3.f-2.f*f);
        float y=luma(r,g,b);
        const float d=mask*f*(.065f*tanhf(y/.065f));
        out[i]=unit(in[i]+(r*(1.f-mask)+d)*amount);
        out[i+1]=unit(in[i+1]+(g*(1.f-mask)+d)*amount);
        out[i+2]=unit(in[i+2]+(b*(1.f-mask)+d)*amount);
    }
}
/* Bilinear sampling with the same center convention and border extension as
 * cv::resize. A zero face pixel remains exactly zero, without evaluating its
 * prediction. This avoids three full-frame confidence expansions. */
static inline float interp(const float *p,int width,int y0,int y1,int x0,int x1,
                           float fx,float fy) {
    const float *r0=p+(size_t)width*y0, *r1=p+(size_t)width*y1;
    const float a=r0[x0]*(1.f-fx)+r0[x1]*fx;
    const float b=r1[x0]*(1.f-fx)+r1[x1]*fx;
    return a*(1.f-fy)+b*fy;
}
static inline float apply(float v, float protection, float k) {
    float out=v*(1.f-k*protection);
    return k!=0.f && out<1e-5f ? 0.f : out;
}
API void sl_protect(size_t first,size_t end,const float *soft,const float *base,
                    float *tone,float *tex,const float *structure,const float *pattern,
                    const float *broad,int w,int h,int sw,int sh,float guard,float freckles) {
    const double kx=(double)sw/w, ky=(double)sh/h;
    for (size_t y=first; y<end; ++y) {
        const float ry=(float)((y+.5)*ky-.5);
        const int y0=ry<0?0:ry>=sh-1?sh-1:(int)ry;
        const int y1=y0>=sh-1?y0:y0+1;
        const float fy=maxf(0.f,ry-y0);
        for(int x=0;x<w;++x) {
            size_t i=y*(size_t)w+x;
            if (base[i]==0 && soft[i]==0) { tone[i]=tex[i]=0; continue; }
            const float rx=(float)((x+.5)*kx-.5);
            const int x0=rx<0?0:rx>=sw-1?sw-1:(int)rx;
            const int x1=x0>=sw-1?x0:x0+1;
            const float fx=maxf(0.f,rx-x0);
            float a=soft[i], b=base[i];
            if(guard) {
                a=apply(a,interp(broad,sw,y0,y1,x0,x1,fx,fy),guard);
                b=apply(b,interp(structure,sw,y0,y1,x0,x1,fx,fy),guard);
            }
            if(freckles)
                b=apply(b,interp(pattern,sw,y0,y1,x0,x1,fx,fy),freckles);
            tone[i]=a; tex[i]=b;
        }
    }
}


/* Interpolating cubic, exact on uniform ramps. Bound every axis by its two
 * nearest samples to avoid sharpening eyelashes into bright halos. Inputs
 * are the bounded inverse coordinates, not rounded fixed-point maps. */
static inline float catmull(float p, float a, float b, float q, float t) {
    const float delta=b-a, x=.5f*(b-p), y=.5f*(q-a);
    const float v=a+t*(x+t*(3.f*delta-2.f*x-y+t*(x+y-2.f*delta)));
    return maxf(minf(a,b),minf(maxf(a,b),v));
}

API void sl_warp(size_t first, size_t end, const float *src, float *dst,
                 const float *mx, const float *my, int w, int h, int channels) {
    for (size_t iy=first; iy<end; iy++) {
        for (int ix=0; ix<w; ix++) {
            const size_t index=iy*(size_t)w+ix;
            float u=mx[index],v=my[index];
            if ((u==(float)ix && v==(float)iy) || !(u>=0 && u<=w-1 && v>=0 && v<=h-1)) {
                for (int k=0;k<channels;k++) dst[index*channels+k]=src[index*channels+k];
                continue;
            }
            int x=(int)u,y=(int)v;
            u-=x; v-=y;
            const int xa=x>0? x-1 : 0, xb=x+1<w?x+1:w-1, xc=x+2<w?x+2:w-1;
            float tmp[4][3];
            for (int j=0;j<4;j++) {
                int row=y+j-1;
                row=row<0?0:row<h?row:h-1;
                const float *line=src+(size_t)row*w*channels;
                for (int k=0;k<channels;k++) {
                    tmp[j][k]=catmull(line[xa*channels+k],line[x*channels+k],
                                      line[xb*channels+k],line[xc*channels+k],u);
                }
            }
            for (int k=0;k<channels;k++)
                dst[index*channels+k]=catmull(tmp[0][k],tmp[1][k],tmp[2][k],tmp[3][k],v);
        }
    }
}

"""Optional local OpenCL kernels. CPU fallback is owned by each caller."""
import os, threading, time, weakref
import numpy as np
_LOCK=threading.RLock();_CTX=None;_QUEUE=None;_PROGRAM=None;_SOURCE=None;_BUFFER=None
STATUS={"device":None,"calls":0,"fallbacks":[],"unavailable":None}
KERNELS=r"""
#pragma OPENCL FP_CONTRACT OFF
float encode(float a){return a<=0.0031308f ? a*12.92f : 1.055f*pow(fmax(a,0.f),1.f/2.4f)-.055f;}
float curve(float x,__global const float* c,int n){
 for(int i=1;i<n;i++){if(x<=c[2*i]){float t=(x-c[2*i-2])/(c[2*i]-c[2*i-2]);return c[2*i-1]+t*(c[2*i+1]-c[2*i-1]);}}
 return c[2*n-1];
}
__kernel void color(__global const float* a,__global float* o,int n,__global const float* p,__global const float* c,int nc){
 int i=get_global_id(0);if(i>=n)return;
 float3 v=vload3(i,a);v*=p[0];v*=(float3)(p[1],p[2],p[3]);
 v=(float3)(encode(v.x),encode(v.y),encode(v.z));
 float L=clamp(v.x*.2126f+v.y*.7152f+v.z*.0722f,0.f,1.f),z=1.f-L;
 float d=p[4]*.0022f*pown(L,3)+p[5]*.004f*sqrt(L)*z*z+p[6]*.0025f*pown(L,5)+p[7]*.0015f*pown(z,5);
 v+=d; if(p[8]!=0.f)v=(v-.5f)*(1.f+p[8]/100.f)+.5f;v=clamp(v,0.f,1.f);
 if(nc>0)v=(float3)(curve(v.x,c,nc),curve(v.y,c,nc),curve(v.z,c,nc));
 if(p[9]!=0.f||p[10]!=0.f){L=v.x*.2126f+v.y*.7152f+v.z*.0722f;float ch=fmax(v.x,fmax(v.y,v.z))-fmin(v.x,fmin(v.y,v.z));float s=(1.f+p[9]/100.f)*(1.f+p[10]/100.f*(1.f-ch)*(1.f-ch));v=clamp((v-L)*s+L,0.f,1.f);}
 vstore3(v,i,o);
}
__kernel void cube(__global const float* a,__global float* o,int n,__global const float* table,int sz,__global const float* domain,float mix){
 int i=get_global_id(0);if(i>=n)return;float3 src=vload3(i,a);
 float3 low=vload3(0,domain),high=vload3(1,domain);
 float3 co=clamp((src-low)/(high-low),0.f,1.f)*(sz-1);int3 lo=convert_int3(floor(co)),hi=min(lo+1,sz-1);float3 f=co-convert_float3(lo),t=(float3)(0.f);
 for(int b=0;b<2;b++)for(int g=0;g<2;g++)for(int r=0;r<2;r++){
 int bi=b?hi.z:lo.z,gi=g?hi.y:lo.y,ri=r?hi.x:lo.x;
 float w=(b?f.z:1.f-f.z)*(g?f.y:1.f-f.y)*(r?f.x:1.f-f.x);
 t+=vload3((bi*sz+gi)*sz+ri,table)*w;}
 vstore3(src*(1.f-mix)+t*mix,i,o);
}
"""
def enabled():
    """False after an initialization failure, until the user retries."""
    return os.environ.get("QINGYING_GPU", "1") != "0" and STATUS["unavailable"] is None


def retry():
    """Allow a fresh discovery attempt after the user changes GPU settings."""
    with _LOCK:
        STATUS["unavailable"] = None
        STATUS["fallbacks"].clear()


def _devices(cl):
    devices = []
    for platform in cl.get_platforms():
        try:
            devices.extend(d for d in platform.get_devices() if d.type & cl.device_type.GPU)
        except cl.Error:
            # A stale integrated-GPU driver need not block the discrete GPU.
            continue
    return sorted(devices, key=lambda d: ("NVIDIA" not in d.vendor, -int(d.global_mem_size)))


def _init():
    global _CTX, _QUEUE, _PROGRAM
    if _CTX is not None:
        return
    if STATUS["unavailable"]:
        raise RuntimeError(STATUS["unavailable"])
    try:
        import pyopencl as cl
        devices = _devices(cl)
        if not devices:
            raise RuntimeError("No OpenCL GPU")
        last_error = None
        for device in devices:
            try:
                ctx = cl.Context([device])
                queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
                program = cl.Program(ctx, KERNELS).build(options=[])
            except cl.Error as error:
                last_error = error
                continue
            _CTX, _QUEUE, _PROGRAM = ctx, queue, program
            STATUS.update(device=device.name, vendor=device.vendor, driver=device.driver_version,
                          memory_bytes=int(device.global_mem_size),
                          max_allocation_bytes=int(device.max_mem_alloc_size))
            return
        raise RuntimeError(f"OpenCL initialization failed: {last_error}")
    except Exception as error:
        STATUS["unavailable"] = str(error)[:500] or type(error).__name__
        raise


def failed(error):
    text = f"{type(error).__name__}: {error}"[:500]
    with _LOCK:
        if text not in STATUS["fallbacks"]:
            STATUS["fallbacks"].append(text)
            del STATUS["fallbacks"][:-8]


def _input(a, cache=False):
    global _SOURCE, _BUFFER
    import pyopencl as cl
    if cache and _SOURCE is not None and _SOURCE() is a and _BUFFER is not None:
        return _BUFFER
    if _SOURCE is not None and _SOURCE() is None:
        _SOURCE = _BUFFER = None
    size = a.size * np.dtype(np.float32).itemsize
    # Reserve room for source, temporary and output plus driver/UI resources.
    if size > STATUS["max_allocation_bytes"] or size * 4 > STATUS["memory_bytes"]:
        raise MemoryError("图像超过 OpenCL 单块分配或可用显存预算")
    buf = cl.Buffer(_CTX, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                    hostbuf=np.ascontiguousarray(a, dtype=np.float32))
    if cache and not a.flags.writeable and size <= 400 * 1024 * 1024:
        _SOURCE, _BUFFER = weakref.ref(a), buf
    return buf


def color(a,p):
 with _LOCK:
  _init();import pyopencl as cl
  start=time.perf_counter();temp,tint=p["temperature"]/100.,p["tint"]/100.
  gains=np.exp(np.array([temp*.30+tint*.10,-tint*.20,-temp*.30+tint*.10],np.float32));gains/=float(gains@np.array([.2126,.7152,.0722],np.float32))
  values=np.array([2.**p["exposure"],*gains,*[p[k] for k in ["highlights","shadows","whites","blacks","contrast","saturation","vibrance"]]],np.float32)
  points=np.array(p["curve"],np.float32).ravel();nc=0 if p["curve"]==[[0.,0.],[1.,1.]] else len(points)//2
  flags=cl.mem_flags;src=_input(a,True);result=np.empty(a.shape,np.float32);dest=cl.Buffer(_CTX,flags.WRITE_ONLY,result.nbytes)
  params=cl.Buffer(_CTX,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=values);curves=cl.Buffer(_CTX,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=points)
  event=cl.Kernel(_PROGRAM,"color")(_QUEUE,(a.size//3,),None,src,dest,np.int32(a.size//3),params,curves,np.int32(nc))
  cl.enqueue_copy(_QUEUE,result,dest).wait();STATUS.update(calls=STATUS["calls"]+1,last_kernel_ms=(event.profile.end-event.profile.start)/1e6,last_total_ms=(time.perf_counter()-start)*1000,last_operation="color")
  return result
def cube(a,lut,amount):
 with _LOCK:
  _init();import pyopencl as cl
  flags=cl.mem_flags;src=_input(a);result=np.empty(a.shape,np.float32);dest=cl.Buffer(_CTX,flags.WRITE_ONLY,result.nbytes)
  table=cl.Buffer(_CTX,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(lut.values,np.float32))
  domain=cl.Buffer(_CTX,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=np.array([lut.domain_min,lut.domain_max],np.float32))
  e=cl.Kernel(_PROGRAM,"cube")(_QUEUE,(a.size//3,),None,src,dest,np.int32(a.size//3),table,np.int32(lut.size),domain,np.float32(amount/100.))
  cl.enqueue_copy(_QUEUE,result,dest).wait();STATUS.update(calls=STATUS["calls"]+1,last_kernel_ms=(e.profile.end-e.profile.start)/1e6,last_operation="cube")
  return result


KERNELS += r"""
int refl(int x,int n){if(n==1)return 0;while(x<0||x>=n){x=x<0?-x:2*n-x-2;}return x;}
__kernel void blur_h(__global const float* a,__global float* tmp,int w,int h,__global const float* k,int radius,int mode){
 int i=get_global_id(0);if(i>=w*h)return;int x=i%w,y=i/w;float3 v=(float3)(0.f);
 for(int j=-radius;j<=radius;j++){float3 q=vload3(y*w+refl(x+j,w),a);if(mode==0)q=(float3)(q.x*.2126f+q.y*.7152f+q.z*.0722f);v+=q*k[j+radius];}vstore3(v,i,tmp);
}
__kernel void blur_v_mix(__global const float* a,__global const float* tmp,__global float* out,int w,int h,__global const float* k,int radius,int mode,float amount){
 int i=get_global_id(0);if(i>=w*h)return;int x=i%w,y=i/w;float3 v=(float3)(0.f);
 for(int j=-radius;j<=radius;j++)v+=vload3(refl(y+j,h)*w+x,tmp)*k[j+radius];
 float3 src=vload3(i,a),fine=src-v;if(mode==0)fine=(float3)(src.x*.2126f+src.y*.7152f+src.z*.0722f)-v;
 vstore3(clamp(src+fine*amount,0.f,1.f),i,out);
}
"""
def detail(a,sigma,amount,mode):
 with _LOCK:
  _init();import pyopencl as cl;import cv2
  size=max(3,int(round(sigma*8+1))|1);radius=size//2
  if size>129:raise ValueError("Gaussian radius uses CPU fallback")
  coeff=np.ravel(cv2.getGaussianKernel(size,sigma,cv2.CV_32F))
  flags=cl.mem_flags;src=_input(a);temp=cl.Buffer(_CTX,flags.READ_WRITE,a.nbytes);dest=cl.Buffer(_CTX,flags.WRITE_ONLY,a.nbytes)
  weights=cl.Buffer(_CTX,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=coeff);h,w=a.shape[:2];n=h*w
  cl.Kernel(_PROGRAM,"blur_h")(_QUEUE,(n,),None,src,temp,np.int32(w),np.int32(h),weights,np.int32(radius),np.int32(mode))
  e=cl.Kernel(_PROGRAM,"blur_v_mix")(_QUEUE,(n,),None,src,temp,dest,np.int32(w),np.int32(h),weights,np.int32(radius),np.int32(mode),np.float32(amount))
  result=np.empty(a.shape,np.float32);cl.enqueue_copy(_QUEUE,result,dest).wait()
  STATUS.update(calls=STATUS["calls"]+1,last_operation="texture" if mode==0 else "sharpness")
  return result


KERNELS += r"""
__kernel void gaussian_h(__global const float* a,__global float* tmp,int w,int h,int channels,__global const float* k,int radius){
 int i=get_global_id(0);if(i>=w*h*channels)return;int c=i%channels,p=i/channels,x=p%w,y=p/w;float sum=0.f;
 for(int j=-radius;j<=radius;j++)sum+=a[(y*w+refl(x+j,w))*channels+c]*k[j+radius];tmp[i]=sum;
}
__kernel void gaussian_v(__global const float* tmp,__global float* out,int w,int h,int channels,__global const float* k,int radius){
 int i=get_global_id(0);if(i>=w*h*channels)return;int c=i%channels,p=i/channels,x=p%w,y=p/w;float sum=0.f;
 for(int j=-radius;j<=radius;j++)sum+=tmp[(refl(y+j,h)*w+x)*channels+c]*k[j+radius];out[i]=sum;
}
"""
def gaussian(a,sigma):
 with _LOCK:
  _init();import pyopencl as cl;import cv2
  coeff=np.ravel(cv2.getGaussianKernel(max(3,int(round(sigma*8+1))|1),sigma,cv2.CV_32F));radius=len(coeff)//2
  shape=a.shape;channels=1 if a.ndim==2 else a.shape[2];h,w=a.shape[:2]
  original=np.ascontiguousarray(a,np.float32);flags=cl.mem_flags;src=_input(original);tmp=cl.Buffer(_CTX,flags.READ_WRITE,original.nbytes);dest=cl.Buffer(_CTX,flags.WRITE_ONLY,original.nbytes)
  weights=cl.Buffer(_CTX,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=coeff)
  args=(np.int32(w),np.int32(h),np.int32(channels),weights,np.int32(radius))
  cl.Kernel(_PROGRAM,"gaussian_h")(_QUEUE,(original.size,),None,src,tmp,*args)
  cl.Kernel(_PROGRAM,"gaussian_v")(_QUEUE,(original.size,),None,tmp,dest,*args)
  result=np.empty(shape,np.float32);cl.enqueue_copy(_QUEUE,result,dest).wait()
  STATUS.update(calls=STATUS["calls"]+1,last_operation="local_gaussian")
  return result


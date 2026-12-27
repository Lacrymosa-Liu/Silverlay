# Build and verify · 构建与验证

Run commands from the repository root. Use a fresh checkout or the official source ZIP. Python 3.12 x64 is the target. No API key or separately downloaded model is needed. For the everyday Windows path see [Install](INSTALL.md).

以下命令从项目根目录执行。使用全新检出或随版本提供的源码 ZIP，目标为 64 位 Python 3.12。无需 API Key 或另下模型。摄影师日常安装请看[启动说明](INSTALL.md)。

## Windows

**A. Local runtime · 随目录安装**  
Run `Install.cmd` and then `Start.cmd`. The source ZIP intentionally omits the launcher binary. The setup ZIP adds the launcher and CPU DLL, along with their sources. Both can use the same Python runtime.

**B. Developer venv · 开发环境**  
With native Windows x64 CPython 3.12 installed, use a fresh source directory without `runtime`. `Setup.cmd` creates `.venv` and installs the [Windows wheel pins](../app/requirements-win-amd64.txt). If both environments exist, the launch scripts prefer `runtime`. The development venv does not install the Wine compatibility library.

```powershell
.\Setup.cmd
.\Start.cmd
.\Diagnose.cmd
.\Benchmark.cmd --cpu-only
```

方案 A 由安装脚本准备随目录移动的运行环境。源码包以 `Start.cmd` 启动，安装包额外提供原生启动器与 CPU 库。方案 B 用已安装的原生 Windows Python 创建虚拟环境，适合开发者。启动脚本优先选择 `runtime`。虚拟环境路径不包含 Wine 专用的兼容库。

## Linux verification · Linux 验证

The release tests used Python 3.12.14 on x86-64 Linux. Install the Qt platform libraries and a native graphics stack for interactive use. The offscreen checks require the Qt shared libraries even without a display. The Linux requirements pin direct dependencies. The fully hashed Windows lock is specific to its target.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-check.txt
python app/tools/build_pixels.py --target linux
export QINGYING_GPU=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python packaging/check_setup.py
python check_studio.py
python app/tools/doctor.py
(cd app && QT_QPA_PLATFORM=offscreen python -m pytest -q tests -ra)
python app/tools/benchmark_device.py --cpu-only --out ../device-checks
```

On a desktop, launch with `python app/main.py`. To test the fallback without the compiled library, omit the build in a fresh checkout. The native path requires GCC. Read [the evidence](validation/README.md) for sample-dependent skips and the difference between a real GPU call and a CPU fallback.

Linux 验证用 x86-64、Python 3.12.14，需备 Qt 平台库。无界面测试也需能加载相关动态库。普通桌面启动用 `python app/main.py`。可在全新目录省去编译步骤，测试纯 Python 与数组库回退路径。Linux 清单固定直接依赖，包含全部 wheel 哈希的安装清单只适用于 Windows。测试计数、外部样片跳过及 CPU 回退含义见[实测记录](validation/README.md)。

## Rebuild the installer · 重建安装包

The archive script uses only Python's standard library plus MinGW-w64 for Win64 compilation. The reference build used a Linux host, Python 3.12.14, zlib 1.3.2, Debian's MinGW-w64 GCC 14 POSIX cross-compiler and GNU Binutils 2.44. The release snapshot can be built without network access. Choose a new output directory outside the checkout.

```bash
python packaging/build.py --out ../silverlay-build \
  --cc x86_64-w64-mingw32-gcc-posix \
  --windres x86_64-w64-mingw32-windres
(cd ../silverlay-build && sha256sum -c SHA256SUMS.txt)
```

Use `--source-only` without MinGW for a source archive. For native Windows toolchains, supply the paths of the corresponding 64-bit GCC and windres. Rebuild from the official source archive without a Git checkout by keeping its two manifest files intact. A generic repository download without Git metadata or release manifests can run the program and build components directly.

```bash
python app/windows/build_launcher.py --cc x86_64-w64-mingw32-gcc-posix --out ../win/Silverlay.exe
python app/tools/build_pixels.py --cc x86_64-w64-mingw32-gcc-posix --target win64 --out ../win/_pixels
```

Release ZIPs use a sorted file list, normalized timestamps and internal SHA-256 inventories. Both native outputs are stripped, with PE insertion timestamps omitted. The CPU DLL has a fixed preferred base for reproducibility. Runtime address randomization remains enabled. Different compiler, linker or compression versions can change the archive bytes. The official source ZIP and matching Git revision identify the code.

脚本只收录已提交的文件，或经原始清单核验的正式源码包文件。在仓库外新建输出目录。仅打源码包可用 `--source-only`。若用 GitHub 自动生成且缺少 .git 和发行清单的普通下载包，仍可启动源码或按上方命令单独编译启动器和 CPU 库。使用原生 Windows 工具链时传入相应 x64 GCC 和 windres 路径。归档顺序和时间统一，每个包有内部摘要。Windows 程序和 DLL 均不写入编译时间，DLL 固定首选基址，保留系统的地址随机化。不同工具链和压缩库可能产生不同文件摘要。

## Runtime inputs and source data · 依赖与资源

```bash
python app/tools/build_windows_runtime.py --dest ../local/Silverlay/runtime --cache ../local/cache
```

Use a new `runtime` path next to a copy of `app`. Add `--offline` with all [60 locked inputs](../app/tools/runtime-win-amd64.json) present in the cache. The builder verifies each file and preserves existing installations. This builds a local Windows runtime, not a redistributable bundle. Inspect [third-party terms](../THIRD_PARTY_NOTICES.md) before sharing any assembled environment.

The checked-in model, font, lens and film assets are the inputs to the ordinary build. Conversion scripts and provenance are listed in the notices for anyone auditing the data. Regenerating those assets is separate from compiling the program.

以上命令适合在独立的 `app` 副本旁准备 Windows 运行目录。缓存已有全部 60 项时加 `--offline`。本机生成的环境不属于此次再分发内容。常规构建直接使用已核验的模型、字体、镜头和胶片数据，资源转换脚本及上游版本见[第三方声明](../THIRD_PARTY_NOTICES.md)。

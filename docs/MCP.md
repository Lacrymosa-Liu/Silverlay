# Local batch and MCP · 本机批处理与 MCP

The GUI and CLI share the editor. The MCP service has a separate in-memory session and uses standard input/output. It does not read an unsaved GUI window. Save the project first. Use absolute paths in MCP. Run only with a trusted client and review [privacy considerations](../SECURITY.md).

桌面端、命令行和 MCP 共用编辑引擎。MCP 服务独立运行，经标准输入输出通信，无法看到桌面端尚未保存的调整。请先保存项目。MCP 使用绝对路径，仅连接可信客户端。[隐私说明](../SECURITY.md)

## Try the two bundled files · 用两张随包样片试跑

Run in PowerShell from the extracted directory after setup. Use a new, empty output folder each time. Photos passed directly are analyzed and developed. With the supplied landscapes, warnings about an unavailable face are expected.

安装好后在解压目录打开 PowerShell。每次使用新的空目录。直接给照片时会逐张分析和调整，随包风景照可能提示未找到人脸。

```powershell
.\StudioBatch.cmd --out "..\Trial-01" --cull --look per_photo --max-edge 960 --quality 95 ".\samples\photos\garden.jpg" ".\samples\photos\city.jpg"
```

For an existing project the default is to apply its saved settings. The following command exports only frames marked keep. Replace these example drive paths with your own.

已保存的项目默认沿用现有参数。下例只导出标记留用的照片。请替换示例盘符与路径。

```powershell
.\StudioBatch.cmd --out "D:\Proof\Order-A" --pick keep --max-edge 2048 "D:\Shoots\Set.qystudio"
```

- `--list files.txt` reads literal paths, one line per file in UTF-8, relative to that list. `--batch-size` controls the number of inputs per request (1–100). Culling supplies suggestions within the request.  
  清单每行一张，UTF-8 编码，相对路径以清单为准。每次请求 1–100 张。相似片比较限于同一批请求。
- `--subject neutral` disables automatic style routing for the primary and unassigned people. `--shape 0` requests no new face shaping. `--preserve` keeps the current makeup. Run `.\StudioBatch.cmd --help` for the available looks.  
  通用方向可跳过自动分型。塑形请求设零不再新增脸型调整。保留妆面可用 `--preserve`。详细选项见命令帮助。
- `--develop` explicitly recalculates an existing project's edits in a new copy. `--master 1` follows the first imported photograph where matching is possible. `--preset` applies a preset instead of automatic look options. `--pick all` includes rejected images.  
  重新估算已存项目需明确指定 `--develop`，结果保存在副本。主图编号从原始导入顺序的 1 开始。预设和自动风格参数互斥。`--pick all` 包含已排除的照片。
- Inspect `report.json` and the output files in `Exports`. The report and `session.log` may contain local paths. Keep those private. Exit 0 means the requested processing and file checks completed. Check warnings before delivery.  
  检查 `report.json` 和 `Exports` 目录。报告和日志可能含本机路径，请勿公开。退出码 0 表示流程及文件核验完成，仍须复核警告和实际画质。

## Connect a client · 连接客户端

Example for clients using `mcpServers`. Update both paths to the actual installation. You can also run `MCP.cmd`. In the source venv use `.venv\Scripts\python.exe` without `-I` so the local app modules resolve.

以下是支持 `mcpServers` 配置的客户端示例。替换两个路径，也可以启动根目录的 `MCP.cmd`。源码虚拟环境请改用虚拟环境内的解释器并去掉 `-I`。

```json
{
  "mcpServers": {
    "silverlay": {
      "command": "D:\\Silverlay\\runtime\\python.exe",
      "args": ["-I", "-B", "-X", "utf8", "D:\\Silverlay\\app\\mcp_main.py"]
    }
  }
}
```

| Task · 用途 | Tools · 37 项 |
| --- | --- |
| Capabilities · 能力与目录 | `get_capabilities`, `get_parameter_schema`, `list_styles`, `list_film_profiles` |
| Session · 会话 | `open_photo`, `get_parameters`, `set_parameters`, `undo`, `redo` |
| Analysis · 定位与建议 | `detect_faces`, `select_face`, `analyze_photo`, `apply_auto` |
| Shape · 脸型试算 | `get_face_plan_context`, `validate_face_plan`, `preview_face_plan` |
| Layers · 图层与校样 | `get_retouch_state`, `set_retouch_state`, `render_mask`, `render_preview` |
| Single image · 单张 | `save_recipe`, `load_recipe`, `export_photo`, `save_preset`, `apply_preset` |
| Studio · 项目 | `create_project`, `list_project`, `cull_project`, `open_project_photo`, `save_project_photo`, `develop_project`, `export_project` |
| Proofs · 客户选片 | `create_proof_book`, `review_client_picks`, `accept_client_picks` |
| XMP · 选片标记 | `review_xmp_marks`, `apply_xmp_marks` |

Read the schema, retain the returned revision, send `expected_revision` on operations that require it and inspect a preview before delivery. A stale revision is rejected. Review selection files or XMP marks before applying them. Supply only the approved indices with the current review key. XMP exchange concerns culling metadata, not arbitrary editing recipes.

先读取参数结构，保存会话返回的修订号。需要时携带 `expected_revision`，交付前检查预览。旧修订号会被拒绝。先核对客户选片或 XMP 标记，用最新核对结果提交明确选中的编号。XMP 交流范围限于选片标记。

[Recorded Windows discovery · Windows 工具发现记录](validation/wine/mcp.json)

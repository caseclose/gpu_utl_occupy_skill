# 加速卡网页看板

看板可同时显示使用 NVIDIA GPU、寒武纪 MLU 或华为昇腾 NPU 的 Linux 节点。逐卡显示利用率、显存、温度、功耗和最近一小时趋势，并记录进程变动。字段以驱动实际提供的数据为准。采集端需要 Python 3.8+ 和相应监控工具，查看端只需要 Python 3.8+。通过 SSH 读取其他机器时，使用现有 SSH 配置与密钥。

## NVIDIA GPU 节点

在每台要采集的节点上，从仓库根目录启动采集。

```bash
python3 scripts/dashboard/agent.py collect
```

节点默认只做监控。需要网页占卡控制时，可另外编译低优先级 CUDA worker。该 worker 需要支持 Volta 或更新架构的 NVIDIA GPU 和可用的 CUDA 工具链。下例用当前可见 GPU 的架构编译。较旧的工具链可用对应的 `sm_XX` 作为编译目标。 [NVCC 编译选项](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-compiler-driver-nvcc/index.html)

```bash
mkdir -p ~/.local/state/gpu-occupy/dashboard
nvcc -O2 -arch=native scripts/dashboard/pulse.cu \
  -o ~/.local/state/gpu-occupy/dashboard/pulse
python3 scripts/dashboard/agent.py collect \
  --pulse ~/.local/state/gpu-occupy/dashboard/pulse
```

每台节点只需运行一个采集器。首次启动时所有 GPU 的占卡开关均关闭。设备设置按 GPU UUID 保存，手动启动 `collect` 时沿用已保存的设置。最低优先级 CUDA stream 按占空比发短脉冲，整卡利用率以驱动实测为准。

## 寒武纪 MLU 和华为昇腾 NPU 节点

在节点上从仓库根目录启动只读采集。MLU 使用 `cnmon`，NPU 使用 `npu-smi info`。以下两条命令各自对应一种硬件。 [Cambricon 的 cnmon 示例](https://github.com/Cambricon/paddle_mlu/blob/master/install/paddle_install_cn.md) · [昇腾 npu-smi 文档](https://www.hiascend.com/doc_center/source/zh/Atlas%20300I%20Duo%20Inference%20Card/Atlas%20300I%20Duo%20Inference%20Card/apn_016.html)

```bash
python3 scripts/dashboard/agent.py collect --backend mlu --state ~/.local/state/gpu-occupy/mlu
python3 scripts/dashboard/agent.py collect --backend npu --state ~/.local/state/gpu-occupy/npu
```

启用控制时，激活与设备匹配的 PyTorch 环境，并用 `--device-map` 指定监控设备 ID 到 PyTorch **逻辑编号**的 JSON 映射。容器可能重新排列可见设备，先核对对应关系，再写入映射。设备 ID 可从状态目录 `latest.json` 的 `gpus[].uuid` 读取。示例中的地址和编号请替换为当前节点的值。

```json
{"MLU-0000:03:00.0": 0, "MLU-0000:16:00.0": 1}
```

```bash
python3 scripts/dashboard/agent.py collect --backend mlu \
  --state ~/.local/state/gpu-occupy/mlu --device-map /path/to/mlu-map.json
```

NPU 使用同样的方式，将 `--backend` 改为 `npu` 并使用对应的状态目录和映射。NPU ID 示例为 `NPU-0000:87:00.0-1`，末位是芯片 ID。同一节点只映射需要控制的卡。可用 `--size` 调整占卡矩阵边长。MLU／NPU 检测到其他设备进程时会释放自己的 worker。设备进程表无法可靠读取时，控制暂不可用。厂商工具只返回宿主机 PID、采集器又无法匹配容器内 worker 时，优先在能看见对应进程的节点环境运行采集器。

## 自动恢复采集

在每台需要守护的 Linux 设备节点上运行 `scripts/dashboard/watchdog.sh`。首个参数为采集器的状态目录，后续参数沿用该节点的硬件和占卡选项。守护程序需要 Bash 和 util-linux 提供的 `flock`、`setsid`，并继承启动时的 Python 环境。需要指定解释器时，可设置 `GPU_OCCUPY_PYTHON`。

```bash
# NVIDIA 只读监控
scripts/dashboard/watchdog.sh ~/.local/state/gpu-occupy/dashboard

# MLU 监控和手动占卡控制
scripts/dashboard/watchdog.sh ~/.local/state/gpu-occupy/mlu \
  --backend mlu --device-map /path/to/mlu-map.json
```

需要控制 NVIDIA 时传入 `--pulse`。NPU 节点使用 `--backend npu` 和对应的状态目录及设备映射。长期运行时，由该节点已有的服务管理器托管守护程序。守护程序启动时立即检查一次，之后每 15 分钟检查采集器锁。发现采集器退出会自动启动采集，并将输出写入状态目录的 `collector.log`。中断可能持续到下一轮检查。整个容器被停止或重建时，需要随容器重新启动守护程序。

自动恢复会保留已保存的目标值。原本启用的卡显示「待重新开启」，在网页上选择卡并点击「开启 / 更新」后，才会对这些卡启动占卡。占卡依赖失效时，自动恢复会先启动只读采集。看板采样超过 30 秒未更新时会显示「数据过期」。

## 在查看端启动网页

在本机创建 JSON 配置。例如，将一个本机采集源和一个 SSH 采集源放在同一页：

```json
{
  "nodes": [
    {"name": "本机", "state": "~/.local/state/gpu-occupy/dashboard"},
    {
      "name": "GPU 节点 B",
      "ssh": "gpu-node-b",
      "agent": "gpu_utl_occupy_skill/scripts/dashboard/agent.py",
      "state": "~/.local/state/gpu-occupy/dashboard"
    }
  ]
}
```

只看 SSH 节点时可以省略本机条目。将 `ssh` 换成可免交互连接的 SSH 别名。将 `agent` 换成远端实际脚本路径，相对路径以 SSH 登录目录为起点。有共享盘时，`ssh` 可以指向跳板机，`state` 指向该节点采集器写入的共享目录。各节点使用独立的状态目录。

```bash
python3 scripts/gpu_dashboard.py --config /path/to/nodes.json
```

打开 <http://127.0.0.1:8801/>。可用 `--port` 改本机端口。用 Ctrl+C 停止查看端。节点上的采集器独立运行，Ctrl+C 停止采集时释放该实例创建的占卡 worker。

展开「集群总览」可比较各节点的在线卡数、利用率、显存、占卡状态和采样时间。按住总览行或节点卡片上的六点手柄拖动，可调整节点顺序。松手后两处同步，也可聚焦手柄用方向键调整。卡片上的「备注」可设置显示名称。

备注和顺序由看板服务统一保存，使用同一个服务的浏览器会随页面刷新同步。显示偏好写入配置文件同目录，例如 `nodes.json.view-preferences.json`，该目录需允许看板服务写入。升级后，用保存了旧备注或排序的浏览器打开一次。在服务仍无共享偏好时，页面会自动导入该浏览器的旧设置。

## 控制和进程来源

选节点后可单点切换一张卡，或按住鼠标拖框选中多张卡。拖框会替换当前节点的选择，按 Esc 可取消。填写 1–100 的目标百分比后，按「开启 / 更新」提交。右上角可选择深色、浅色或跟随系统。

设置通常在下一次采样应用，控制只作用于该采集器创建的 worker。存在其他 GPU 进程且整卡负载达到让出阈值时，NVIDIA 采集器会释放自己的 worker。需要只读采集时，省略 `--pulse` 或 `--device-map`。

目标 T ≤ 20% 时，worker 使用固定占空比。T > 20% 时，每张卡独立选取 T ± 8 个百分点内的占空比，裁剪到 0%–100% 后分段过渡。NVIDIA 的切换相隔 24–40 秒，每次用约 6 秒过渡。现有 NVIDIA 部署更新占卡策略时需重新编译 `pulse` 并重启采集器，已保存的卡设置会继续使用。

归因接受两类证据。能将驱动 PID 与进程及 GPU 设备匹配时，显示相应容器 PID 和命令标记。驱动记录只能与受管进程间接对应时，显示「推定」。显示「未知」表示证据不足。可能相关但未匹配的容器进程列在「容器内疑似任务」。日志保存有限的进程元数据。完整的命令参数和环境变量不会写入日志。

采集间隔为 10 秒。指标和进程变动保存在 `--state` 目录内，保留约 7 天。网页提供最近一小时趋势和每台节点最近 250 条进程变动。

查看端独立读取每个节点的实时状态与历史数据。实时读取失败后会重试，历史读取失败时保留上次曲线和事件。升级查看端时请同时更新 SSH 采集源使用的 `scripts/dashboard/agent.py`。若所有节点同时过期，可先检查跳板机到状态目录的读取延迟，SSH 登录正常也可能遇到共享盘阻塞。

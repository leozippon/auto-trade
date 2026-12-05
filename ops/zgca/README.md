# ZGCA A100 工作流

`ops/zgca/zgca.py` 把在 ZGCA A100 开发机上跑一轮研究的整个周期做成八个子命令：`up`、`deploy`、`run`、`resume`、`status`、`sync`、`sync-rounds`、`down`。它只调用平台工具包的两个入口：`instance` 查看与启停实例，`dev` 经跳板登录开发机，并用它的四个原语补装基础工具（`bootstrap`）、做带比对的传输（`copy`）、写仅属主可读的文件（`put`）和报告 GPU、磁盘与 tmux（`report`）。工具包是 `~/compute` 仓库里 ZGCA Zenith 集群的目录 `~/compute/zgca-zenith`，工作流按这个路径直接调用其中的入口，不经 `~/compute` 的统一命令 `compute`（cron 的 `PATH` 里没有它）。实例生命周期、个人存储和火山 Docker 这些与项目无关的平台规则只记在工具包的 `README.md` 里，这里只写本项目的步骤和它依赖的实测（GPU 驱动、传输吞吐、宿主上的容器遥测）。沙箱隔离按执行器原样：平台提供的 rootless Docker、`--network none`、非 root 的 agent 用户、只读的策略挂载，这里一概不动；除了填充循环和定时同步，这里不安排任何定时任务，不缓存平台端点，也不在仓库里存放密钥。开发机那一侧的步骤都在 `remote.sh` 里，每次调用把本地这份脚本原样发过去，在登录 shell 里执行，开发机上不会留下过期副本。

```bash
python ops/zgca/zgca.py up
python ops/zgca/zgca.py deploy data/pit_views_seed_research_10y_fundanns_20261110
python ops/zgca/zgca.py run scripts/experiments/create_round_<轮次>.py --dry-run
python ops/zgca/zgca.py resume <实验 id>
python ops/zgca/zgca.py status
python ops/zgca/zgca.py sync <实验 id>
python ops/zgca/zgca.py sync-rounds scripts/experiments/create_round_<轮次>.py
python ops/zgca/zgca.py down
python ops/zgca/zgca.py --instance <平台实例 id> status
```

在本机的 `quant` 环境里运行。`deploy` 要读种子记下的快照配置，`sync-rounds` 要导入轮次文件，这些模块依赖 numpy、pandas 等第三方包；其余子命令不需要它们，系统 `python3` 也能跑。`ZGCA_COMPUTE` 可以把工具包指到别的目录，默认 `~/compute/zgca-zenith`；`ZGCA_GITHUB_PROXY` 是下载 GitHub 发布包时先试的代理前缀（例如 `https://ghfast.top/`）。实例缺省是 `auto-trade-dev-a100x2`（平台 id `mpo06t71crmmtdsrb98ckwk29`；2026-11-02 起是一张 A100-80G，名字沿用建时的两卡）；放在子命令之前的 `--instance <平台实例 id>` 让同一个脚本驱动另一台，`instance` 和 `dev` 都被指到所选的这台，别的实例同时在跑也不会选错。开发机上的布局不随实例改变：仓库根目录是 `/personal_fast_storage/auto-trade`，控制台和 worker 用的 venv 在它旁边的 `/personal_fast_storage/envs/quant`，预训练模型库和 research release 在实例自己的盘上（见[存储布局](#存储布局)）；这些路径只写在 `zgca.py` 里，每次调用时传给 `remote.sh`。

## 各子命令

`up` 就是 `instance start`：已是 RUNNING 就只确认 SSH，否则发出一次启动请求（平台暂时拒绝时由 `instance` 退避重试），等到实例显示 RUNNING 且 SSH 能登录，最后打印本周卡时。

`deploy <种子目录>` 先在本机核对：预构建视图目录在 `data/` 下且预构建已完成（没有 `prebuild_unfinished.json`），它的 `provider.json` 指向的 research release 已经发布在 `data/research_releases/` 下、并记着种子的快照配置，`.env` 存在且设了模型档案点名的键，预训练模型库 `data/pretrained/` 的 `current` 链接指向一个完整的代次（代次目录在、目录里的 `MANIFEST.sha256` 的摘要就是目录名；开发机上新建的实验钉住并挂载这一代），工作树就是它的提交（`git status --porcelain` 为空，否则要求先提交：受管文件按工作树里的内容传过去，开发机上记下的是这个提交），每个带载荷清单 `PAYLOAD.sha256` 的受管研究包，它在 `data/pack_payloads/<包>/` 下的载荷都与清单一致（与实验预检同一个检查，缺文件、多文件或摘要不符即拒绝；载荷由 `scripts/experiments/fetch_pack_payload.py` 取得）。镜像构建要装的两个文件开发机都取不到：GitHub 上的 DuckDB CLI 发布包，和 NVIDIA 的 CUDA 前向兼容包（见下文 [GPU 驱动](#gpu-驱动)）。所以由本机下载一次、缓存在 `.runtime/zgca/`：设了 `ZGCA_GITHUB_PROXY` 时 GitHub 的发布包先经代理、再直连，只有与钉住的 SHA-256 相符的下载才进缓存，缓存里摘要不符的文件直接拒绝；DuckDB CLI 的版本与摘要只钉在 Dockerfile 里，`zgca.py` 从那里读（causal-conv1d 在镜像里从 PyPI 源码编译，开发机经清华镜像取得，不必带过去）。核对都通过、实例在运行，才开始动开发机：有实验在跑时直接拒绝、什么也不改，因为部署会改写和清理它们导入的代码，以 `--delete` 镜像它们读的种子、研究包载荷、release 与模型库，还可能重建它们的镜像；tmux 会话 `autotrade-round` 或 `autotrade-fill` 里还有启动器时同样拒绝，因为它可能在部署中途建出实验；否则先 `dev bootstrap`（新实例的镜像不带 rsync 和 tmux），建好运行时目录，并让 `data/pretrained` 和 `data/research_releases` 成为指向实例盘上同名目录的链接（那里是真实目录或指向别处时拒绝；实例盘上的模型库还是分代次之前的平铺布局、链进代次目录的那一步又没有做完时也拒绝，见[存储布局](#存储布局)），核对实例盘放得下这次要写上去的内容（见下），再依次传输，每一次都由 `dev copy` 传完后以同样参数 dry-run 比对，有差异就停下：

| 内容 | 方式 |
| --- | --- |
| `git ls-files` 列出的受管文件 | 按清单复制，不删除开发机上的多余文件 |
| 模型网关的 key：本机 `.env` 里模型档案点名的那些行（各档案的 key 与地址变量，加上中转站的备用 key） | `dev put` 写成开发机的 `.env`，仅 root 可读，本机不落临时文件，写完核对摘要 |
| 两个构建用文件和受管文件清单 | 复制到开发机的 `.runtime/zgca/` |
| 预构建视图目录 | 精确镜像（`--delete`，硬链接保留） |
| 研究包载荷 `data/pack_payloads/` | 整个目录精确镜像（`--delete`）：本机删掉的载荷（它的包已离开仓库）在开发机上也删掉 |
| 该 release 目录 | 同上，镜像到实例自己的盘 `/ebs/auto-trade/research_releases/<generation>`，但不带种子快照配置不读的文本数据集、分钟线与由分钟线派生的日内 K 线（`intraday_bars_*`）（新闻与分钟线是 release 的大头：b50c220f 的 51.75 GB 里 38.5 GB）；跳过的目录在开发机上保留不删（`--delete` 不带 `--delete-excluded`），同一 release 的另一份预构建视图可能要读 |
| 预训练模型库 | 整个库，即每个代次的目录和 `current` 链接，镜像到实例自己的盘 `/ebs/auto-trade/pretrained`，硬链接保留：各代次共有的文件只传一次，在实例盘上仍是硬链接。两边都有的代次目录之内是精确镜像（`--delete`），库顶层则只增不删：本机没有的代次目录和别的顶层条目在实例盘上原样留着（见[存储布局](#存储布局)）。在准备步骤之后 |
| 这次部署的提交号 | 最后一步，复制成开发机的 `.runtime/zgca/deployed_commit`，`status` 会显示 |

TuShare 令牌、`HF_TOKEN` 等其余变量不离开本机。种子、release 和模型库都原样复制、不改写元数据：其中记下的宿主路径只是记录而不是契约（release 由 generation id 标识，manifest 的来源按相对仓库的位置比较）。清单到位后、传种子之前，开发机按清单清理代码：在含受管文件的顶层目录里删除清单上没有的文件，运行时目录（`data/`、`experiments/`、`logs/`、`results/`、`.runtime/`）从不进入，符号链接、`__pycache__` 和 `*.egg-info` 保留，这样退役的轮次文件不会留在开发机上被启动器或测试读到。然后是准备步骤：装 ripgrep（worker 在会话开始前就拒绝没有 `rg` 的宿主）；venv 不存在时用开发机的 miniconda 建 `/personal_fast_storage/envs/quant`，每次部署都以可编辑方式把本仓库连同控制台与测试工具两组附加依赖（`webui`、`dev`，版本都钉在 `pyproject.toml` 里）装进这个 venv：钉住的版本都已满足时只重做本仓库自身的安装，改过的钉住版本也就由此生效；确认 Docker 可达，再用执行器自己的指纹检查判断沙箱镜像。镜像不存在、或者它烤入的策略契约与这份检出不一致，就按平台的构建办法（旧构建器、默认网桥、`--force-rm`）重建，DuckDB CLI 与兼容包由开发机在网桥网关上临时提供，构建下载后再按同样的摘要各核对一次；有实验在跑时拒绝重建，因为实例盘容不下第二个镜像；构建因磁盘用尽失败时清掉不用的镜像和已停止的容器，冷构建一次。重建后再检查一次，仍不一致即失败。准备步骤最后在镜像里跑一次 GPU 检查，参数与策略容器相同（只读、断网、agent 用户、tmpfs 的 `/tmp`、一张卡）：torch 在卡上算一次矩阵乘、导入 vLLM，跑不起来就失败。

实例盘上的余量在第一次传输之前核对一次：模型库还缺的字节（各代次以硬链接共有的文件只算一次），加上 release 要传的部分（不算跳过的数据集）还缺的字节，再另留 20 GiB 给镜像重建的新层和容器的临时文件。容不下就什么也不传，打印 `dev report` 后以非零退出，分别写明库和 release 还缺多少、盘上空多少。这样放不下的内容不会把实例盘写满，它同时是根盘和 Docker 的镜像存储。开发机上的提交号只属于完成了的部署：建运行时目录那一步先删掉上一次部署记下的提交号，这次的提交号只在前面各步都完成后才记下，所以中途停下的部署（任何一步失败，或实例盘放不下）之后开发机上没有提交号，`run` 和 `resume` 在下一次部署完成之前都拒绝；有实验在跑而拒绝的部署什么也没改，记录照旧。`deploy` 以 `dev report` 收尾。

`run <轮次文件> [启动器参数...]` 要求轮次文件是仓库里的受管文件（否则 `deploy` 不会把它带过去），并且开发机上次部署记下的提交（`deployed_commit`）就是本机的 HEAD：开发机跑的是部署过去的那棵树，不一致或从未部署时拒绝，什么也不启动，先部署这个提交。核对通过后，它先确保控制台在 tmux 会话 `autotrade-console` 里以 `AUTOTRADE_GPU_NAME=A100` 运行并回答 `/api/health`：控制台只用它启动时的代码，所以没有实验在跑时，已有的控制台先被结束、在当前检出上重启，`deploy` 之后建实验就按新代码校验；有实验在跑时保留它，直到实验都结束（等待中的填充循环每一遍都重新连控制台，正赶上重启那几秒的一遍以非零退出、结束循环，`status` 里看得到）。然后把启动器放进 tmux 会话 `autotrade-round`，同样带着 `AUTOTRADE_GPU_NAME=A100`，端口由脚本补上，其余参数（`--dry-run`、`--fill`、实验 id）原样传给轮次文件；输出写到开发机的 `logs/zgca/<轮次文件名>_<UTC 时间>.log`，结束时追加一行 `round-exit <退出码>`。上一轮启动器还在跑时拒绝再启动。启动器创建实验之前要先做起步策略的冒烟回放，在 A100 上实测约两小时；通过的记录在开发机的 `logs/research/smoke/` 下按种子、几何与起步策略字节保存，下次直接复用。

带 `--fill` 而不是 `--dry-run` 时，启动器改放进 tmux 会话 `autotrade-fill`，每十分钟跑一遍，直到轮次里没有待建的实验。一遍 `--fill` 只建当下空闲槽位与空闲卡容得下的实验，其余留作待建，等循环的下一遍。每一遍都追加到同一份 `logs/zgca/fill_<轮次文件名>_<UTC 时间>.log`：某一遍的汇总行报 `0 pending` 时循环以 `round-exit 0` 结束；某一遍以非零退出（创建被拒、控制台不回答）时循环以那个退出码结束，不再重试，留给操作者处理。每一遍开始前先量一次个人存储：配额下的余量不足 40 GiB 或者量不出来（见[存储布局](#存储布局)）时，这一遍不跑启动器，只记一行，例如 `<时间> fill held, no experiment is created this pass: storage: 61.0 of 100 GiB used, 39.0 free (du of /personal_fast_storage), below the 40 GiB floor`，量不出来时冒号后是 `storage: unknown, du of /personal_fast_storage failed (exit 1): <du 的报错>`，du 300 秒内没有量完时是 `storage: unknown, du of /personal_fast_storage did not finish within 300 s`，十分钟后的下一遍再量。它与 `autotrade-round` 分开，之后别的轮次的 `run` 既不等它也不会结束它；同一时间只有一个填充循环，要提前停下就 `~/compute/zgca-zenith/dev tmux kill-session -t autotrade-fill`。

`resume <实验 id>` 让控制台续跑一个 worker 已不在、却没有完成的实验：以 failed 结束的，或者停在被终止、被中断（例如实例重启后）状态的；completed 和 stopped 的拒绝。前提与 `run` 相同，开发机上次部署的提交就是本机的 HEAD；另外实验当前不在跑，配额下的余量也不低于填充循环的 40 GiB 下限。任何一条不满足都直接拒绝，什么也不改。核对通过后它像 `run` 一样确保控制台在跑，删掉本机这个实验的同步标记（见下文 `sync`），再在开发机上向控制台发它自己的续跑请求（`POST /api/experiments/<实验 id>/control`，`{"action": "resume"}`），打印控制台的回答；回答里没有新起的 worker 就以错误退出。删掉标记是为了实验再结束时被定时同步重新取回；控制台拒绝时标记也已删掉，下一遍同步只是再拷一次，结果不变。续跑接着用实验的沙箱工作区，所以可续跑的实验什么都不释放（见 `sync`）。实例重启之后，先用 `resume` 续跑被中断的实验，再启动填充循环。

`status` 先用 `instance show` 打印实例状态与卡时；实例在运行时再用 `dev report` 打印 GPU、根盘与个人存储余量和 tmux 会话；根盘就是实例盘，模型库和 release 占的是它，不计入配额。个人存储的余量是整个共享文件系统的，看不到配额，所以接着打印一行配额下的用量，例如 `storage: 56.2 of 100 GiB used, 43.8 free (du of /personal_fast_storage)`，低于下限时末尾加 `, below the 40 GiB floor`，量不出来时是 `storage: unknown, ...`。然后打印最近一次部署的提交、控制台健康（含空闲槽位与空闲 GPU）、每条在跑实验的状态、阶段与心跳距今的秒数（worker 已不在却没有结束的实验单独标出）、沙箱镜像，最近一份 `create_round_*` 启动器日志的末尾三行（只在它比最近一份填充日志新时显示，更早的是已被填充循环接替的旧轮次；镜像构建日志也在同一目录，不算在内），以及填充循环：会话 `autotrade-fill` 是否在跑、最近一份填充日志的最后一行汇总，结束了的还有它的 `round-exit`。

`sync <实验 id>` 把开发机上这个实验的实验目录（不含 `pit_views/`，那是可从种子重建的 12 GB 缓存）和 `logs/workers/<实验>.log` 用 `dev copy` 拉回本仓库。本地已有同名目录时，只有它的 `hitl/params.json` 记着开发机的实验根（即以前从开发机同步来的副本）才会更新，本机自己的实验和认不出来历的目录一律拒绝覆盖。本地还没有这个实验时，拷贝先落在 `.runtime/zgca/incoming/<实验 id>`，两遍都核对无误后才整体改名进 `experiments/`：rsync 先传 `artifacts/` 后传 `hitl/`，中途断开的拷贝若落在 `experiments/` 里，就是一个缺 `hitl/params.json`、认不出来历因而每次都被拒绝的目录。所以被打断的拷贝（链路断开、进程被结束、定时同步到了时限）不需要手工处理，下一次 `sync` 或定时同步接着拷进同一个目录。已有副本的再次拷贝在原处进行，副本的 `params.json` 一直都在：rsync 不删文件，换文件时先写完临时文件再改名。同步前先打印实验当前的状态；实验还在跑时拒绝同步，因为它的 `status.json` 每几秒改写一次、日志不断增长，拷贝过不了比对，等它结束再同步。“在跑”与 `status`、`deploy`、`down` 和镜像重建的判定都用控制台自己的规则（`hitl_state.running_experiments`）。拷贝完成后，`sync` 再让实验钉住的沙箱镜像 tag（`hitl/sandbox_image.json` 的 `image_ref`）在本机存在，做法与本机实验建 tag 相同：把本机的 `autotrade-sandbox:latest` 打上这个 tag。前提是开发机上这个 tag 的镜像与本机 `autotrade-sandbox:latest` 内置的策略运行时指纹相同，两边各用一个离线、不占 GPU 的容器读出（开发机一侧是 `remote.sh` 的 `image-runtime` 步骤）；指纹不同就不打 tag、以错误退出，说明这个策略在两边镜像一致之前不能在本机跟随；开发机上已没有这个 tag（停机再开会丢 tag，构建因磁盘用尽而冷构建时会清掉不用的镜像）时同样不打 tag、以错误退出，而且重试也打不上。没钉镜像的实验没有 tag 可打。`sync` 把进度记在 `.runtime/zgca/synced/<实验 id>`：开始拷贝前删掉，两次拷贝都核对无误后写 `copied`，打 tag 这一步也成功（或没有 tag 要打、或开发机上已没有这个镜像）后写 `synced`，所以中途被打断的拷贝不留标记。

拷回来的副本是已完成的实验（它的 `hitl/status.json` 是 completed）时，`sync` 接着在开发机上释放这个实验的大件，不论 tag 打没打上：释放只看核对过的副本和开发机上的状态。释放成功、tag 这一步也有了结果时标记写 `released`；tag 被拒的仍记 `copied`，以后每次重试打 tag 时也再释放一次（第二次什么也不删）。释放的是 `pit_views/`、沙箱工作区 `.runtime/sandboxes/<实验 id>`，以及每次尝试结束时归档进来的工作区 `artifacts/run_*/workspace`（单个超过 64 MiB 的文件和研究包副本 `refs/` 不归档；本机副本里留着）。实验目录和其余记录都保留，所以填充循环仍把它算作已建，控制台照常列出。释放由 `remote.sh` 的 `release` 步骤做，“已彻底结束”的判定和删除沿用 `scripts/experiments/prune_pit_views.py`（没有活着的 worker、账本有裁决），此外开发机上的状态也必须是 completed；删除的路径都由实验 id 和固定的子路径拼成，id 带路径分隔符或只由点组成、或路径上有符号链接时拒绝，任何一处被拒都什么也不删，每次释放记一行各项释放了多少。failed、被终止、被中断这些可续跑的实验什么都不释放，续跑要用它们的工作区。重复 `sync` 同一个实验结果相同，再次释放什么也不删。

`sync-rounds [轮次文件...]` 是定时同步的一遍，由本机 cron（`ops/cron/zgca_sync.cron`，安装用 `install_cron.py --block zgca`）每 30 分钟跑一次，输出追加到 `logs/zgca/sync_cron.log`。锁和时限由 `ops/cron/locked.sh` 负责。上一遍还占着锁时（一次拷贝约一小时），到点的这一遍什么也不做，只记一行带时间的 `zgca sync skipped: the previous run still holds .runtime/zgca/sync_cron.lock`，以 0 退出；拷贝期间有一两行是正常的，接连很多行说明占着锁的那一遍卡住了。每一遍最多跑 4 小时（三次拷贝再加余量）：到时 `timeout` 向这一遍的整个进程组发 TERM，`dev`、ssh 和 rsync 随之结束，10 秒后组里还在的进程被强行结束、锁随之释放，并记一行带时间的 `zgca sync stopped: the run reached its time limit`，以 124 退出；被截断的拷贝由下一遍接着拷（见 `sync`）。要提前结束卡住的一遍，就向它的 `timeout` 进程发 TERM（`ps -eo pid,lstart,args | grep '[t]imeout 4h'` 找到它），`timeout` 把它转给自己的整个进程组；复用连接的共享 ssh 自成一组、不在其中，不要动它。同步本身失败时照常记它自己的行、以它自己的非零状态退出，不会记成占锁或到时。它读出这些轮次文件定义的实验：标记是 `released` 的，或者是 `synced` 而副本不是已完成实验的，算已同步，不碰平台；标记是 `synced`、副本是已完成实验的只在开发机上释放；其余的逐个用 `experiment-state` 问一次，全部问完之后才开始拷贝。要碰开发机时先确认实例在运行。开发机上还没有的算待建，worker 还在跑的算在跑，都不拷贝；worker 已不在却没到结束状态（completed、failed、stopped 之外，例如被终止）的算中断，每遍记一行、不同步，要续跑就 `resume`，要按原样取回就手工 `sync`；到了结束状态的才像 `sync` 一样拷贝、打 tag、释放已完成的。标记是 `copied` 的（拷贝完了、tag 被拒）每遍只重试打 tag 和释放、不重新拷贝，并记一行原因，直到两边镜像一致；开发机上已没有它钉住的镜像的，记一行说明重试也打不上这个 tag，算已同步，以后不再过问。被拒的释放算失败、标记不前进，下一遍再试。实例没在运行或平台查询失败时这一遍只记一行，下一遍再试；某个实验失败只记它一行，后面的照常进行。每遍最后一行是带时间的汇总，已同步、未打 tag、在跑、中断、待建、失败各几个（实例问不到时另加未检查的个数与原因）；还没开始就失败的一遍（例如找不到平台入口、轮次文件不在）最后一行同样带时间、以同样的 `zgca sync <轮次>:` 开头，接着是 `ERROR:` 和原因，所以 `tail -1` 连同它的时间就是现状；有失败、未打 tag、实例问不到或这一遍没能开始时以 1 退出。它不开 Paper 账户。cron 文件里的 `ZGCA_ROUNDS` 列出还有实验要取回的 ZGCA 轮次文件：轮次关闭后仍留在里面，直到它的实验都同步回来，并在轮次文件离开仓库之前移出；不在其中的已完成实验由手工 `sync <实验 id>` 释放。

每一遍还把它对这些实验知道的写进本机的 `.runtime/zgca/remote_status.json`（先写临时文件再改名），控制台首页的「在 ZGCA 实例上」一栏只读这个文件，从不连开发机。文件里是这一遍的时间 `pass_at`；实例上的情况截至何时 `checked_at`；这一遍没能问到实例时的错误行 `error`，问到了是 null；轮次文件里的每个实验一项：实验 id、它的轮次文件、这一遍对它的归类 `state`（与汇总行同一组词 `synced`、`untagged`、`running`、`interrupted`、`pending`、`failed`，正在拷回的是 `ended`）、`failed` 的那一行原因 `error`，以及 `experiment-state` 在同一次调用里一并读出的 `remote`。`remote` 是开发机上的状态、阶段与阶段开始时间、会话开始时间和心跳时间，加上进度：已测步数与验证期总步数（第一次 `test` 之前总数为空）、上次 `test` 之后计数的 validate 调用与每步上限 `validates_per_step`、模型调用与上限、API 花费与上限；进度读不出时只留状态与时间，原因写在 `unread`。进度由 `remote.sh` 直接读实验目录里的参数、账本、步骤树和当前尝试的轨迹，不用开发机上部署的代码里的任何函数，所以不必为它重新部署，也不受开发机上部署的是哪个版本影响。一遍写两次：问完全部实验时写一次，要拷回的实验这时记为 `ended`，长达一小时的拷贝期间控制台显示它正在取回；这一遍结束时再写一次。实例没在运行、平台查询失败，或者这一遍还没开始就失败时，文件保留上一次问到的实验和 `checked_at`，只更新 `pass_at` 与 `error`，控制台据此说明它显示的情况因同步失败而过时；被锁跳过或到时限被结束的一遍不改这个文件，控制台在 `checked_at` 超过一小时（两遍的间隔）后同样标为过时；文件里有记为 `ended` 的实验时例外：拷回它的这一遍占着锁，之后的各遍都不会写这个文件，所以控制台写明从 `checked_at` 起正在取回，超过一遍的时限（4 小时）才标为过时。

`down` 就是 `instance stop`：等到 STOPPED 后打印卡时。实例在运行时先做与 `deploy` 相同的检查，有实验或启动器在跑就拒绝，因为停机会结束它们；确要放弃这些实验，直接用 `~/compute/zgca-zenith/instance stop <平台实例 id>`。

## GPU 驱动

镜像里的 torch 2.13 要 CUDA 13，开发机的内核驱动却是 535（CUDA 12.2），`--gpus` 把宿主的这份驱动注入容器。A100 是数据中心卡，可以用 NVIDIA 的前向兼容：较新的用户态驱动跑在较旧的内核驱动上。开发机的构建因此带上构建参数 `CUDA_COMPAT_URL` 和它的摘要 `CUDA_COMPAT_SHA256`（下载的包与摘要不符即构建失败），Dockerfile 的最后一层把 `cuda-compat-13-0` 解到 `/usr/local/cuda-compat`，并只在这时把 `LD_LIBRARY_PATH` 指向它；平台的 GPU 钩子不会自己选用兼容库。本机构建不传这个参数（驱动是 580 以上），那一层是空的。

钉住的是 580.196.07（`zgca.py` 的 `CUDA_COMPAT_*`，摘要与 NVIDIA Debian 12 源的包索引一致）。2026-10-24 在实例上实测（当时是两卡）：内核驱动 535.129.03，`--gpus` 注入容器的是它的用户态驱动（`cuDriverGetVersion` 返回 12020）；宿主上的 `nvidia-smi` 显示 CUDA 12.9，是因为实例自带的镜像装了 `cuda-compat-12-9`；`cuda-compat-13-0` 的 580.65.06 与 580.196.07 都在只读、非 root、断网的容器里 `cuInit` 成功，驱动 API 为 13000，两张卡各分配得到 1 GiB 显存。平台若把内核驱动升到兼容包的版本或更高，兼容包就比内核驱动旧，NVIDIA 不支持这种组合，准备步骤的 GPU 检查会失败：那时换钉更新的兼容包，或在 `remote.sh` 里不再传这个参数。

## 幂等与失败

启停的幂等意图（键何时写下、保留或删除）和平台暂时拒绝时的退避重试都由 `instance` 负责，见 `~/compute/zgca-zenith/README.md` 的“API 与实例生命周期”；启停没有确认到目标状态时，重跑同一个子命令即可。每一步都校验自己的结果，失败就以非零退出并说明原因，没有静默回退。一次平台查询 120 秒得不到回答时，`~/compute/zgca-zenith` 的入口对读请求隔 5 秒重试一次；仍无回答，或请求是写操作，就以一行错误失败，不会无限期地等下去。

## 存储布局

本项目在每个资源区用两处存储。个人存储上的 `/personal_fast_storage/auto-trade` 是这个区的仓库根：代码、`.env`、种子、实验和日志都在这里，同一资源区的实例共用这一份。实验的 `pit_views/` 硬链接种子的文件，所以种子和 `experiments/` 必须在同一个文件系统上。

个人存储 `/personal_fast_storage` 是 GPFS 上有 100 GiB 硬配额的一块（工具包 README 的“存储与配额边界”；`zgca.py` 的 `STORAGE_QUOTA`）。`df` 和 `statvfs` 在那里看到的是整个 3.8 PB 的共享文件系统，所以 `dev report`、控制台建实验时的余量检查和 Agent 工具的余量下限都看不到配额；容器里也没有任何配额工具，`remote.sh` 只能用 `du` 量整棵树，硬链接只算一次，与配额的算法一致，2026-11-20 量一次约一秒；GPFS 上也有过一个小时不返回的 `du`，所以每次最多等 300 秒，超时按量不出来处理。量的结果由 `status` 显示；填充循环和 `resume` 在配额下的余量不足 40 GiB（`STORAGE_FLOOR`）或量不出来时不起新实验，因为一次会话的沙箱工作区长到过 20 GiB，worker 在每次尝试结束时又把工作区（单个超过 64 MiB 的文件和 `refs/` 除外）归档进实验的 `artifacts/run_*/workspace`。2026-11-20 配额写满：一条跑了 18 小时的会话以 `Disk quota exceeded` 失败，随后的填充又建了同轮的两条实验，都当场失败。已完成的实验同步回本机之后由 `sync` 释放它在开发机上的大件（见上文），其余的配额由种子、研究包载荷、venv、日志和还可能续跑的实验占着；载荷每包至多 512 MiB，每次尝试开局另复制一份进会话工作区的 `refs/`；这份能从研究包和载荷库重建，所以不随工作区归档，只在归档旁的省略清单 `workspace.omitted.json` 里记下它和它的字节数。

预训练模型库和 research release 放在实例自己的盘上，即 `/ebs/auto-trade/pretrained` 和 `/ebs/auto-trade/research_releases`，仓库根的 `data/pretrained` 和 `data/research_releases` 是指向它们的链接。两者放在个人存储上都会和种子与实验抢这份配额，又都能放到别处：它们只被原地读取，从不硬链接进实验，本机也各有一份，丢了可以重传。实验只钉住库的一个代次（那一代清单的摘要）和 release 的 generation id；容器启动时解析库的链接、挂载它下面所钉代次的目录，release 只由宿主侧的 worker 经链接读，钉住时实验里只写下清单和质量文件的副本，所以除了这两条链接没有别处知道它们在哪。种子不能这样搬，每个实验都硬链接它。2026-11-27 之前部署的开发机上，`data/research_releases` 还是个人存储上的真实目录，部署建目录那一步拒绝它、什么也不动：开发机上没有实验还要续跑时直接删掉它（`~/compute/zgca-zenith/dev rm -rf /personal_fast_storage/auto-trade/data/research_releases`），否则先把它们钉着的 generation 搬进实例盘（`~/compute/zgca-zenith/dev bash -lc 'mkdir -p /ebs/auto-trade/research_releases && mv /personal_fast_storage/auto-trade/data/research_releases/<generation> /ebs/auto-trade/research_releases/ && rm -rf /personal_fast_storage/auto-trade/data/research_releases'`），再部署。

模型库按代次存放：`/ebs/auto-trade/pretrained` 下每个代次一个目录，目录名是那一代 `MANIFEST.sha256` 的 SHA-256，里面是这一代的模型目录和清单；新代次里没有改动的文件是上一代的硬链接，不另占空间；`current` 链接指向新实验钉住的那一代。钉着某一代的实验只挂载那一代的目录，库里后来新增或替换的模型不会出现在更早的实验里；旧代次留着，钉着它的实验就还能续跑。分代次之前部署的开发机上，模型库还是平铺布局（模型目录和 `MANIFEST.sha256` 直接放在 `/ebs/auto-trade/pretrained` 下）：它没有链进自己的代次目录时，部署建目录那一步拒绝、什么也不动，因为镜像会把整个库重传一遍（约 51 GiB，四到五小时）。算数的是链接这一步做完了：平铺清单的摘要对应的代次目录在，这一步最后才建的 `current` 链接也在；清单读不出来时同样拒绝。没有实验在跑时先把它链进代次目录，再部署：

```bash
~/compute/zgca-zenith/dev bash -lc 'set -eu; cd /ebs/auto-trade/pretrained; X=$(sha256sum < MANIFEST.sha256 | cut -d" " -f1); set -- */; mkdir "$X"; cp -al "$@" "$X"/; cp -p MANIFEST.sha256 "$X"/; ln -s "$X" current; ls -la'
```

这一步只建硬链接、复制清单，不动原有文件，开发机上已部署的旧代码照常读平铺的那一份。随后的 `deploy` 不删库顶层的条目，平铺的那一份因此还留在实例盘上（与代次目录共用 inode，不另占空间）；部署核对无误、新代码已在开发机上之后，按名字手工删掉它，字节仍由代次目录持有：`~/compute/zgca-zenith/dev bash -lc 'cd /ebs/auto-trade/pretrained && rm -rf MANIFEST.sha256 <平铺的各模型目录>'`。

实例盘同时是实例的根和 Docker 的镜像存储。缺省实例原先 100 GiB 的数据盘放不下本机原先十个模型的库（133.6 GiB）再加一个约 15 GiB 的镜像，所以两台主机用同一份精简的库：`ca36a7ce…` 这一代是十二个模型目录（在 `7561ea51…` 的六个之上，Kronos 的三个检查点与两个分词器另占 0.5 GiB，Chronos-2 另占 0.45 GiB），两代共有的文件只存一份，整个库约 51.0 GiB。2026-11-27 数据盘扩到 197 GiB，库、release、镜像连同 20 GiB 余量都放得下。

公共存储不放本项目的任何东西：组织的公共对象存储对组织内每个账户可读、没有删除接口，上传还可能产生费用；`/public_fast_storage` 是 POSIX 共享，资源区 5 的任何实例都能以 root 改写。由 TuShare 数据派生的种子和 release 受许可约束，只能放私有存储，即个人存储和实例自己的盘；开源模型库也不放在公共存储上。2026-10-14 测吞吐时在对象存储 `s-lzp26-probe/` 下留了六个零字节对象，无法删除。

## 一个周期的开销

卡时规则见 `~/compute/zgca-zenith/README.md` 的“存储与配额边界”。全新的根要把种子（十年那颗约 20 GB）、release 里种子要读的部分（约 13 GB）和模型库（约 54 GB）传一遍。本机经跳板向开发机 rsync 的吞吐 2026-10-19 实测为 3.1–3.7 MB/s（每 10 GB 约 45–55 分钟），按它算，种子与 release 要两个多小时，模型库四到五小时；实例盘上已有的模型和 release 不再传。之后 `deploy` 只传差异，几分钟内完成；准备步骤冷构建镜像加 GPU 检查约二十分钟，镜像缓存命中时不到一分钟。起步策略的冒烟约两小时；一条 HCM 整期实验约七小时。

## 已接受的局限

`/personal_fast_storage` 按资源区隔离、同一资源区内的实例共用，所以用 `--instance` 驱动的另一台若与缺省实例在同一资源区，两台读写的是同一个仓库根目录：代码、`.env`、种子、实验目录和日志都是同一份，一台上的 `deploy` 改的也是另一台正在用的代码，一台的 `status` 会把另一台在跑的实验标成 worker 已不在，`deploy` 和 `down` 的在跑检查也看不到另一台的实验。两台同时跑实验时要放在不同资源区，或者同一时间只让一台有实验。

实例盘上的模型库、release 和镜像停机再开后仍在，这是观察而不是保证；丢了就要重传模型库和 release，下一次 `deploy` 按缺的字节传，在那之前开发机上建不了也起不了实验。

`deploy` 从不删实例盘上的模型库代次：本机删掉的代次在那里原样留着，那里钉着它的实验照常续跑。要在实例盘上删一个代次，先查开发机上的实验钉着哪些代次（运维文档「预训练模型库」），没有实验钉着它再手工删（`~/compute/zgca-zenith/dev bash -lc 'cd /ebs/auto-trade/pretrained && find <摘要> -type d -exec chmod u+w {} + && rm -rf <摘要>'`）。只留在实例盘上的代次若有本机没有的文件，部署前的余量核对不知道它们：它拿本机的库与实例盘上库的总字节相比，会少算这次要传的量；只加模型的代次没有这样的文件。

`deploy` 只在仍含受管文件的顶层目录里清理：整个退出版本库的顶层目录和仓库根下不再受管的文件仍留在开发机上。镜像只在合同指纹说它缺失或过期时重建，所以只改 Dockerfile、合同文件不变的改动不会让实例重建，要先在实例上删掉镜像 tag 再部署。`deploy` 本身不重启控制台，下一次 `run` 在没有实验运行时才重启它；部署之后若先有实验经旧控制台建起（例如填充循环），新的建实验校验或参数表要等它们结束、再 `run` 时才生效。`status` 只认 `create_round_*` 与 `fill_create_round_*` 命名的启动器日志。

`deploy` 只镜像这次点名的种子和它的 release，从不删除开发机上以前部署的种子与 release：旧种子占着 100 GiB 的个人存储配额（2026-11-10 两份种子各约 20 GB、两份当时还在个人存储上的 release 各约 13 GB，连同实验与 smoke 暂存把配额写满，一遍填充的 smoke 以 `Disk quota exceeded` 失败），旧 release 占着实例盘，算在部署的余量核对里。换种子之后，等开发机上没有未结束的实验再钉旧种子和旧 release，就手工删掉它们：`~/compute/zgca-zenith/dev rm -rf /personal_fast_storage/auto-trade/data/<旧种子目录> /ebs/auto-trade/research_releases/<旧 generation>`。实验的 `pit_views/` 硬链接着种子的文件（可从种子重建，`sync` 也不拉回）；已完成实验的那份在同步后已释放，其余结束状态的实验还留着它，要连这些 `pit_views/` 一起删掉才真正腾出配额。

模型服务的 key 在实例存在期间一直留在开发机的 `.env` 里（仅 root 可读），停机不清除；其中本机 vLLM 网关的 key 只有在某个对话角色跑在本机模型上时 worker 才要求，开发机上没有这个网关，所以用不上。`sync` 不拉回开发机上的模型服务会话日志（`data/llm_conversations/`）：日志按服务方、模型、日期和 worker 进程号分文件，几个实验写在同一棵目录里，续跑换了进程号的旧文件也无从按实验认出，一条 gpt-6 实验就有数百 MB；要用时整棵取回，`~/compute/zgca-zenith/dev rsync -a dev:/personal_fast_storage/auto-trade/data/llm_conversations/ <本地目录>/`（有实验在跑时目录仍在增长，所以不用 `dev copy` 比对）。

在实例上定版、同步回本机的策略和本机的一样可以开 Paper 账户跟随：建账户只按本机的实验目录重建设置，不读参数里记着的实例实验根和沙箱根；控制台对标为“通过”的策略显示建账户的按钮。建账户时本机还要核对两件事，缺一就拒绝且什么都不写：注册的策略字节与账本为它记下的指纹一致，钉住的镜像 tag 在本机存在并内置本机代码要求的策略运行时，这个 tag 由上面的 `sync` 或定时同步打上。

定时同步对每个实验只取回一次：`resume` 删掉标记，经它续跑的实验结束后会再取回；在控制台页面上直接续跑的不会，结束后要手工 `sync`（手工 `sync` 也重写标记）。这样的实验在那之前不会被释放，因为本机副本还是它续跑前的状态。

配额的检查只是某一时刻的量：40 GiB 是留出的余量而不是保证，已经在跑的会话仍可能把配额写满；`du` 遍历时正赶上会话删除文件会报错，那一次按量不出来处理（`status` 显示 unknown，填充那一遍不建）。释放只覆盖同步回来的已完成实验，failed 和 stopped 的实验、旧种子与 release、对话日志都不在其内。worker 在每次会话结束时把工作区复制（而不是移动）进实验的 `artifacts`，所以那一刻要另有一份工作区大小的余量。

开发机上平台的 Docker daemon 在自己的 PID 命名空间里、不向宿主暴露容器的 cgroup，所以宿主一侧读不到容器的资源：结果里的峰值内存、内存上限和 GPU 峰值都是策略 worker 在容器里自己报的，GPU 峰值只是 torch 分配器的高水位，算下限；没作答就被终止的调用没有这些读数，分配器之外占用的显存也不计入。开发机上的一切又都以 root 运行，不受目录权限位约束。所以在开发机宿主上跑单元测试时，依赖目录权限位的测试会失败，Docker 沙箱以 uid 61000 运行，不受影响。离线测试在 `tests/unit/test_zgca_workflow.py`，用模拟的 `instance`、`dev` 和本机 `docker`，不访问网络也不启停实例；那些入口本身的测试是 `~/compute/tests/zgca-zenith-offline.py`。
